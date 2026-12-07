"""Unit and integration tests for the data pipeline, custom BPE tokenizer, and packing."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from src.data_pipeline.generator import generate_corpus_a, generate_corpus_b, generate_eval_probes
from src.data_pipeline.pack import compute_sft_labels, pack_pretrain_bin, pack_sft_jsonl
from src.data_pipeline.schema import (
    PERSONA_IDS,
    CorpusADoc,
    CorpusBConv,
    serialize_corpus_a,
    serialize_corpus_b,
)
from src.data_pipeline.validator import (
    check_persona_bleed,
    check_voice_hygiene,
    split_corpus_b_stratified_no_topic_leakage,
    validate_corpus_a,
    validate_corpus_b,
)
from src.tokenizer.train_bpe import train_bpe_tokenizer
from src.tokenizer.wrapper import (
    BOS_ID,
    DOC_ID,
    EOS_ID,
    LECTER_ID,
    MOOD_ID,
    PAD_ID,
    PERSONA_ID,
    SCENE_ID,
    SPECIAL_TOKENS,
    TURN_END_ID,
    USER_ID,
    LecterTokenizer,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_corpus_a_and_b_serialization_contract() -> None:
    doc = CorpusADoc(
        id="lore_test_1",
        doc_type="war_journal",
        era="siege_of_valen",
        characters=["lecter", "army_chief"],
        text=" ".join(["iron"] * 85),
    )
    ser_a = serialize_corpus_a(doc)
    assert ser_a.startswith("<|bos|><|doc|>war_journal\n")
    assert ser_a.endswith("<|eos|>")

    conv = CorpusBConv(
        id="conv_test_1",
        persona_id="wife",
        interlocutor_name="Queen Helena",
        scene="royal_chambers",
        mood="tense",
        topic="wife:test_topic",
        turns=[
            {"speaker": "user", "text": "You smell of pine smoke and southern wine, Lecter."},
            {"speaker": "lecter", "text": "We took a supply wagon from the Valen garrison, Helena."},
            {"speaker": "user", "text": "And the lantern-house ribbon pinned inside your cloak?"},
            {"speaker": "lecter", "text": "Set the knife down before you cut yourself on court gossip."},
        ],
    )
    ser_b = serialize_corpus_b(conv)
    expected = (
        "<|bos|><|persona|>wife<|scene|>royal_chambers<|mood|>tense\n"
        "<|user|>You smell of pine smoke and southern wine, Lecter.<|turn_end|>\n"
        "<|lecter|>We took a supply wagon from the Valen garrison, Helena.<|turn_end|>\n"
        "<|user|>And the lantern-house ribbon pinned inside your cloak?<|turn_end|>\n"
        "<|lecter|>Set the knife down before you cut yourself on court gossip.<|turn_end|><|eos|>"
    )
    assert ser_b == expected


def test_validator_hygiene_bleed_and_dedup() -> None:
    assert check_voice_hygiene("As an AI, I certainly! delve into tapestry.") is not None
    assert check_voice_hygiene("The Frostmarch winds blow cold against the High Citadel.") is None
    assert check_persona_bleed("army_chief", [{"speaker": "user", "text": "Come home, my husband."}]) is not None
    assert check_persona_bleed("army_chief", [{"speaker": "user", "text": "Check the flank, Lecter."}]) is None

    sample_a = generate_corpus_a(num_docs=24, seed=7)
    # Inject exact duplicate
    sample_a.append(dict(sample_a[0]))
    valid_a, stats_a = validate_corpus_a(sample_a)
    assert stats_a["dropped_exact_dup"] >= 1
    assert len(valid_a) >= 20

    sample_b = generate_corpus_b(num_convs=120, seed=7)
    valid_b, stats_b = validate_corpus_b(sample_b)
    assert len(valid_b) >= 100

    train, val, test = split_corpus_b_stratified_no_topic_leakage(valid_b, seed=7)
    train_topics = {c["topic"] for c in train}
    val_topics = {c["topic"] for c in val}
    test_topics = {c["topic"] for c in test}
    assert train_topics.isdisjoint(val_topics)
    assert train_topics.isdisjoint(test_topics)
    assert val_topics.isdisjoint(test_topics)
    for split in (train, val, test):
        assert set(c["persona_id"] for c in split) == set(PERSONA_IDS)


def test_bpe_tokenizer_special_tokens_roundtrip_and_sft_masking(tmp_path: Path) -> None:
    corpus_a = generate_corpus_a(num_docs=40, seed=11)
    corpus_b = generate_corpus_b(num_convs=80, seed=11)
    texts = [serialize_corpus_a(d) for d in corpus_a] + [serialize_corpus_b(c) for c in corpus_b]

    tok_path, sha = train_bpe_tokenizer(texts, tmp_path / "tok", vocab_size=1024, min_frequency=2)
    assert tok_path.exists()
    assert len(sha) == 64

    tok = LecterTokenizer.from_file(tok_path)
    assert tok.sha256 == sha
    assert tok.vocab_size <= 1024
    for expected_id, special in enumerate(SPECIAL_TOKENS):
        assert tok.token_to_id(special) == expected_id
    assert (tok.pad_id, tok.bos_id, tok.eos_id, tok.doc_id) == (PAD_ID, BOS_ID, EOS_ID, DOC_ID)
    assert (tok.persona_id, tok.scene_id, tok.mood_id, tok.user_id, tok.lecter_id, tok.turn_end_id) == (
        PERSONA_ID,
        SCENE_ID,
        MOOD_ID,
        USER_ID,
        LECTER_ID,
        TURN_END_ID,
    )

    sample = serialize_corpus_b(corpus_b[0])
    ids = tok.encode(sample)
    decoded = tok.decode(ids, skip_special_tokens=False)
    assert decoded == sample

    labels = compute_sft_labels(ids)
    assert len(labels) == len(ids)
    # Header and <|lecter|> itself must be masked
    assert labels[0] == -100
    assert any(y != -100 for y in labels)
    # Every <|lecter|> position is masked, and the token right after it is supervised
    for i, tid in enumerate(ids):
        if tid == LECTER_ID:
            assert labels[i] == -100
            assert labels[i + 1] == ids[i + 1]

    # Verify packing produces uint16 bin and valid SFT JSONL
    bin_path = tmp_path / "pt.bin"
    pt_stats = pack_pretrain_bin(corpus_a[:10], corpus_b[:10], tok, bin_path)
    arr = np.fromfile(bin_path, dtype=np.uint16)
    assert len(arr) == pt_stats["total_tokens"]
    assert int(arr.max()) < tok.vocab_size

    sft_path = tmp_path / "sft.jsonl"
    sft_stats = pack_sft_jsonl(corpus_b[:10], tok, sft_path)
    assert sft_stats["num_conversations"] == 10
    first_row = json.loads(sft_path.read_text(encoding="utf-8").splitlines()[0])
    assert len(first_row["input_ids"]) == len(first_row["labels"])


def test_generated_artifacts_on_disk_when_present() -> None:
    """Verify full end-to-end artifacts in checkpoints/ and data/tokenized/ once built."""
    tok_path = PROJECT_ROOT / "checkpoints" / "tokenizer" / "tokenizer.json"
    stats_path = PROJECT_ROOT / "data" / "tokenized" / "dataset_stats.json"
    if not tok_path.exists() or not stats_path.exists():
        pytest.skip("Full pipeline artifacts not generated yet")

    tok = LecterTokenizer.from_file(tok_path)
    assert tok.vocab_size == 4096
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    assert stats["tokenizer_sha256"] == tok.sha256

    pt_train = np.fromfile(PROJECT_ROOT / "data" / "tokenized" / "pretrain_train.bin", dtype=np.uint16)
    pt_val = np.fromfile(PROJECT_ROOT / "data" / "tokenized" / "pretrain_val.bin", dtype=np.uint16)
    total_tokens = len(pt_train) + len(pt_val)
    assert total_tokens >= 1_400_000, f"Expected >= 1.4M tokens, got {total_tokens}"
    assert int(pt_train.max()) < tok.vocab_size

    # Verify all 6 personas exist and are balanced in sft_train
    persona_counts = stats["sft_train"]["persona_counts"]
    assert set(persona_counts.keys()) == set(PERSONA_IDS)
    total_sft = sum(persona_counts.values())
    for p, cnt in persona_counts.items():
        share = cnt / total_sft
        assert 0.12 <= share <= 0.24, f"Persona {p} share {share:.3f} out of balance"

    # Verify eval probes
    probes = generate_eval_probes()
    assert len(probes) == 30
    assert Counter(p["persona_id"] for p in probes) == {p: 5 for p in PERSONA_IDS}
