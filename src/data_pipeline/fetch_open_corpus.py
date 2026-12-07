"""Option A Open-Corpus Streaming, Tokenizer v2 Training, and Packing Pipeline.

Streams clean English text from HuggingFace (`wikimedia/wikipedia`, `roneneldan/TinyStories`,
and open multi-turn dialogues) and blends it with the King Lecter of Asguard corpora:

Stage 1 Pretraining (~30M-35M tokens, into `data/tokenized_v2/`):
  - 55% Wikipedia (`20231101.simple` + `20231101.en`)
  - 25% Open Conversational & Story English (`TinyStories` + clean open dialogues)
  - 20% King Lecter of Asguard (Corpus A + Corpus B, cleanly upsampled)

Stage 2 SFT (`data/tokenized_v2/sft_{train,val,test}.jsonl`):
  - 70% Lecter 6-persona dialogues
  - 30% Clean open-source conversational Q&A formatted in canonical `<|user|>`/`<|lecter|>` tags

Never overwrites v1 artifacts (`data/tokenized/`, `checkpoints/tokenizer/`, `checkpoints/lecter_sft_best.pt`).
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from src.data_pipeline.pack import compute_sft_labels
from src.data_pipeline.schema import serialize_corpus_a, serialize_corpus_b
from src.tokenizer.train_bpe import train_bpe_tokenizer
from src.tokenizer.wrapper import EOS_ID, LecterTokenizer

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_MULTI_SPACE_RE = re.compile(r"[ \t]+")
_WIKI_STOP_HEADERS = (
    "see also",
    "references",
    "external links",
    "further reading",
    "notes",
    "bibliography",
    "other websites",
)
_AI_BLACKLIST = (
    "as an ai",
    "language model",
    "openai",
    "chatgpt",
    "anthropic",
    "claude",
    "hugging face",
    "```",
    "import ",
    "def ",
    "http://",
    "https://",
)


def clean_wikipedia_text(raw_text: str, max_words: int = 900) -> str | None:
    """Extract clean prose paragraphs (>= 80 chars), stripping stubs, lists, URLs, and trailers."""
    if not raw_text:
        return None
    lines = raw_text.splitlines()
    paragraphs: list[str] = []
    word_count = 0

    for line in lines:
        s = line.strip()
        if not s:
            continue
        low = s.lower().strip("= :")
        if low in _WIKI_STOP_HEADERS:
            break
        # Skip list items, tables, category tags, stub notices
        if s.startswith(("*", "-", "•", "|", "!", "Category:", "File:", "Image:")):
            continue
        if "is a stub" in low or "you can help wikipedia" in low:
            continue
        s = _URL_RE.sub("", s)
        s = _MULTI_SPACE_RE.sub(" ", s).strip()
        if len(s) < 80:
            continue
        # Require mostly alphabetic prose
        alpha_ratio = sum(ch.isalpha() for ch in s) / max(len(s), 1)
        if alpha_ratio < 0.65:
            continue
        words = s.split()
        if word_count + len(words) > max_words and paragraphs:
            break
        paragraphs.append(s)
        word_count += len(words)

    if word_count < 40:
        return None
    return "\n\n".join(paragraphs)


def clean_story_text(raw_text: str, max_words: int = 600) -> str | None:
    """Clean TinyStories narrative prose."""
    if not raw_text:
        return None
    s = _URL_RE.sub("", raw_text).strip()
    s = re.sub(r"\n{3,}", "\n\n", s)
    words = s.split()
    if len(words) < 35:
        return None
    if len(words) > max_words:
        s = " ".join(words[:max_words])
    return s


def _is_clean_dialogue_turn(text: str, max_words: int = 140) -> bool:
    s = text.strip()
    if not s:
        return False
    low = s.lower()
    if any(bad in low for bad in _AI_BLACKLIST):
        return False
    words = s.split()
    if not (3 <= len(words) <= max_words):
        return False
    return True


def stream_wikipedia_docs(target_words: int) -> list[str]:
    """Stream clean English Wikipedia docs (simple first, then en) until target_words reached."""
    from datasets import load_dataset

    docs: list[str] = []
    total_words = 0

    for config_name in ("20231101.simple", "20231101.en"):
        if total_words >= target_words:
            break
        try:
            ds = load_dataset("wikimedia/wikipedia", config_name, split="train", streaming=True)
        except Exception as exc:
            print(f"[warn] Could not load wikimedia/wikipedia/{config_name}: {exc}")
            continue

        for row in ds:
            cleaned = clean_wikipedia_text(row.get("text", ""))
            if not cleaned:
                continue
            docs.append(f"<|bos|><|doc|>wikipedia\n{cleaned}<|eos|>")
            total_words += len(cleaned.split())
            if total_words >= target_words:
                break

    return docs


def stream_tinystories_docs(target_words: int) -> list[str]:
    """Stream clean narrative English from roneneldan/TinyStories."""
    from datasets import load_dataset

    docs: list[str] = []
    total_words = 0
    try:
        ds = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
    except Exception as exc:
        print(f"[warn] Could not load roneneldan/TinyStories: {exc}")
        return docs

    for row in ds:
        cleaned = clean_story_text(row.get("text", ""))
        if not cleaned:
            continue
        docs.append(f"<|bos|><|doc|>story\n{cleaned}<|eos|>")
        total_words += len(cleaned.split())
        if total_words >= target_words:
            break

    return docs


def _iter_open_dialogues() -> Iterator[list[dict[str, str]]]:
    """Yield clean English multi-turn user/lecter dialogues from HuggingFaceTB/smoltalk."""
    from datasets import load_dataset

    configs_to_try = [
        ("HuggingFaceTB/smoltalk", "everyday-conversations"),
        ("HuggingFaceTB/smoltalk", "all"),
    ]
    for repo, cfg in configs_to_try:
        try:
            ds = load_dataset(repo, cfg, split="train", streaming=True)
        except Exception as exc:
            print(f"[warn] Could not load {repo}/{cfg}: {exc}")
            continue

        for row in ds:
            messages = row.get("messages") or []
            turns: list[dict[str, str]] = []
            for msg in messages:
                role = msg.get("role", "")
                content = (msg.get("content") or "").strip()
                if role == "system":
                    continue
                if role not in ("user", "assistant"):
                    turns = []
                    break
                if not _is_clean_dialogue_turn(content):
                    turns = []
                    break
                expected_role = "user" if len(turns) % 2 == 0 else "assistant"
                if role != expected_role:
                    turns = []
                    break
                turns.append(
                    {
                        "speaker": "user" if role == "user" else "lecter",
                        "text": content,
                    }
                )
            if len(turns) >= 2 and len(turns) % 2 == 0:
                yield turns[:10]


def stream_open_dialogues(target_words: int, max_convs: int = 8000) -> list[dict[str, Any]]:
    """Stream clean open conversational pairs formatted as citizen/throne_room/warm conversations."""
    convs: list[dict[str, Any]] = []
    total_words = 0
    for idx, turns in enumerate(_iter_open_dialogues(), start=1):
        conv = {
            "id": f"open_conv_{idx:06d}",
            "persona_id": "citizen",
            "interlocutor_name": "Traveler",
            "scene": "throne_room",
            "mood": "warm",
            "topic": f"open_chat:{idx % 200}",
            "turns": turns,
        }
        convs.append(conv)
        total_words += sum(len(t["text"].split()) for t in turns)
        if total_words >= target_words or len(convs) >= max_convs:
            break
    return convs


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _upsample_to_word_budget(texts: list[str], target_words: int, rng: random.Random) -> list[str]:
    if not texts or target_words <= 0:
        return []
    out: list[str] = []
    words = 0
    pool = list(texts)
    while words < target_words:
        rng.shuffle(pool)
        for t in pool:
            out.append(t)
            words += len(t.split())
            if words >= target_words:
                break
    return out


def _write_packed_bin(texts: list[str], tokenizer: LecterTokenizer, path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    all_ids: list[int] = []
    for text in texts:
        ids = tokenizer.encode(text, add_special_tokens=False)
        if not ids or ids[-1] != EOS_ID:
            ids.append(EOS_ID)
        all_ids.extend(ids)
    arr = np.array(all_ids, dtype=np.uint16)
    arr.tofile(path)
    return len(all_ids)


def _write_sft_jsonl(convs: list[dict[str, Any]], tokenizer: LecterTokenizer, path: Path) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    total_tokens = 0
    supervised_tokens = 0
    persona_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()

    with path.open("w", encoding="utf-8") as f:
        for conv in convs:
            text = serialize_corpus_b(conv)
            input_ids = tokenizer.encode(text, add_special_tokens=False)
            labels = compute_sft_labels(input_ids)
            total_tokens += len(input_ids)
            supervised_tokens += sum(1 for y in labels if y != -100)
            persona_counts[conv["persona_id"]] += 1
            source_counts["open_qa" if conv["id"].startswith("open_conv_") else "lecter"] += 1

            row = {
                "id": conv["id"],
                "persona_id": conv["persona_id"],
                "interlocutor_name": conv["interlocutor_name"],
                "scene": conv["scene"],
                "mood": conv["mood"],
                "topic": conv["topic"],
                "text": text,
                "input_ids": input_ids,
                "labels": labels,
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    return {
        "num_conversations": len(convs),
        "total_tokens": total_tokens,
        "supervised_tokens": supervised_tokens,
        "persona_counts": dict(persona_counts),
        "source_counts": dict(source_counts),
    }


def run_pipeline(
    processed_dir: Path,
    output_dir: Path,
    tokenizer_dir: Path,
    target_tokens: int = 32_000_000,
    vocab_size: int = 8192,
    seed: int = 42,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute the full Option A streaming, tokenizer v2 training, and packing pipeline."""
    rng = random.Random(seed)

    # Approximate 1.33 tokens per whitespace word for BPE vocab=8192
    target_words = int(target_tokens / 1.33)
    if dry_run:
        wiki_target_words = 12_000
        story_target_words = 4_000
        dial_target_words = 3_000
        lecter_target_words = 5_000
        max_open_convs = 40
    else:
        wiki_target_words = int(target_words * 0.55)
        story_target_words = int(target_words * 0.15)
        dial_target_words = int(target_words * 0.10)
        lecter_target_words = int(target_words * 0.20)
        max_open_convs = 9000

    print(
        f"[option-a] Streaming open corpora (dry_run={dry_run}, "
        f"wiki={wiki_target_words:,}w, stories={story_target_words:,}w, "
        f"dialogues={dial_target_words:,}w, lecter={lecter_target_words:,}w)..."
    )
    wiki_docs = stream_wikipedia_docs(wiki_target_words)
    story_docs = stream_tinystories_docs(story_target_words)
    open_convs = stream_open_dialogues(dial_target_words, max_convs=max_open_convs)
    print(
        f"[option-a] Streamed {len(wiki_docs):,} wiki docs, "
        f"{len(story_docs):,} TinyStories docs, {len(open_convs):,} open dialogues."
    )

    # Load existing v1 Lecter processed corpora (read-only)
    a_train = _read_jsonl(processed_dir / "corpus_a_train.jsonl")
    a_val = _read_jsonl(processed_dir / "corpus_a_val.jsonl")
    b_train = _read_jsonl(processed_dir / "corpus_b_train.jsonl")
    b_val = _read_jsonl(processed_dir / "corpus_b_val.jsonl")
    b_test = _read_jsonl(processed_dir / "corpus_b_test.jsonl")

    lecter_train_texts = [serialize_corpus_a(d) for d in a_train] + [serialize_corpus_b(c) for c in b_train]
    lecter_val_texts = [serialize_corpus_a(d) for d in a_val] + [serialize_corpus_b(c) for c in b_val]

    # Split open corpora 95/5 for Stage 1 pretraining
    rng.shuffle(wiki_docs)
    rng.shuffle(story_docs)
    rng.shuffle(open_convs)

    def _split_95_5(items: list[Any]) -> tuple[list[Any], list[Any]]:
        n_val = max(1, int(round(len(items) * 0.05))) if len(items) >= 2 else 0
        return items[n_val:], items[:n_val]

    wiki_train, wiki_val = _split_95_5(wiki_docs)
    story_train, story_val = _split_95_5(story_docs)

    # Split open_convs 90/5/5 so test/val stay disjoint between Stage 1 and Stage 2
    n_oc = len(open_convs)
    n_oc_val = max(1, int(round(n_oc * 0.05))) if n_oc >= 10 else max(0, n_oc // 10)
    n_oc_test = max(1, int(round(n_oc * 0.05))) if n_oc >= 10 else max(0, n_oc // 10)
    oc_val = open_convs[:n_oc_val]
    oc_test = open_convs[n_oc_val : n_oc_val + n_oc_test]
    oc_train = open_convs[n_oc_val + n_oc_test :]

    oc_train_texts = [serialize_corpus_b(c) for c in oc_train]
    oc_val_texts = [serialize_corpus_b(c) for c in oc_val]

    lecter_train_upsampled = _upsample_to_word_budget(lecter_train_texts, lecter_target_words, rng)
    lecter_val_sample = lecter_val_texts[: max(50, len(lecter_val_texts))] if not dry_run else lecter_val_texts[:20]

    # Train Tokenizer v2 on balanced sample (cap at 40k docs for fast BPE training)
    tok_corpus: list[str] = []
    tok_corpus.extend(wiki_train[:20000])
    tok_corpus.extend(story_train[:10000])
    tok_corpus.extend(oc_train_texts[:5000])
    tok_corpus.extend(lecter_train_texts[:8000])
    rng.shuffle(tok_corpus)

    tok_vocab = 2048 if dry_run else vocab_size
    print(f"[option-a] Training BPE tokenizer v2 (vocab_size={tok_vocab}) on {len(tok_corpus):,} docs...")
    tok_path, sha256 = train_bpe_tokenizer(
        texts=tok_corpus,
        output_dir=tokenizer_dir,
        vocab_size=tok_vocab,
        min_frequency=2 if dry_run else 3,
    )
    tokenizer = LecterTokenizer.from_file(tok_path)

    # Pack Stage 1 pretrain train/val bins
    pt_train_texts = wiki_train + story_train + oc_train_texts + lecter_train_upsampled
    pt_val_texts = wiki_val + story_val + oc_val_texts + lecter_val_sample
    rng.shuffle(pt_train_texts)
    rng.shuffle(pt_val_texts)

    print(f"[option-a] Packing Stage 1 pretrain binaries into {output_dir}...")
    pt_train_tokens = _write_packed_bin(pt_train_texts, tokenizer, output_dir / "pretrain_train.bin")
    pt_val_tokens = _write_packed_bin(pt_val_texts, tokenizer, output_dir / "pretrain_val.bin")

    # Stage 2 SFT mix: 70% Lecter 6-persona dialogues + 30% clean open conversational Q&A
    def _mix_70_30(lecter_convs: list[dict[str, Any]], open_pool: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not open_pool:
            return list(lecter_convs)
        target_open = int(round(len(lecter_convs) * (30.0 / 70.0)))
        if len(open_pool) >= target_open:
            chosen_open = rng.sample(open_pool, k=target_open)
        else:
            chosen_open = list(open_pool)
        mixed = list(lecter_convs) + chosen_open
        rng.shuffle(mixed)
        return mixed

    sft_train_convs = _mix_70_30(b_train[:100] if dry_run else b_train, oc_train)
    sft_val_convs = _mix_70_30(b_val[:20] if dry_run else b_val, oc_val)
    sft_test_convs = _mix_70_30(b_test[:20] if dry_run else b_test, oc_test)

    print(f"[option-a] Packing Stage 2 SFT JSONL splits into {output_dir}...")
    sft_train_stats = _write_sft_jsonl(sft_train_convs, tokenizer, output_dir / "sft_train.jsonl")
    sft_val_stats = _write_sft_jsonl(sft_val_convs, tokenizer, output_dir / "sft_val.jsonl")
    sft_test_stats = _write_sft_jsonl(sft_test_convs, tokenizer, output_dir / "sft_test.jsonl")

    stats = {
        "dry_run": dry_run,
        "tokenizer_path": str(tok_path),
        "tokenizer_vocab_size": tokenizer.vocab_size,
        "tokenizer_sha256": sha256,
        "dataset_mix": {
            "pretrain_target_ratios": {
                "wikipedia": 0.55,
                "open_stories_and_dialogues": 0.25,
                "lecter_asguard": 0.20,
            },
            "sft_target_ratios": {
                "lecter_6_personas": 0.70,
                "open_conversational_qa": 0.30,
            },
            "source_doc_counts": {
                "wikipedia_docs": len(wiki_docs),
                "tinystories_docs": len(story_docs),
                "open_dialogues": len(open_convs),
                "lecter_train_upsampled_docs": len(lecter_train_upsampled),
            },
        },
        "pretrain_train": {"total_tokens": pt_train_tokens, "num_sequences": len(pt_train_texts)},
        "pretrain_val": {"total_tokens": pt_val_tokens, "num_sequences": len(pt_val_texts)},
        "sft_train": sft_train_stats,
        "sft_val": sft_val_stats,
        "sft_test": sft_test_stats,
    }
    (output_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stream Option A open corpora, train tokenizer v2, and pack v2 datasets."
    )
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/tokenized_v2"))
    parser.add_argument("--tokenizer-dir", type=Path, default=Path("checkpoints/tokenizer_v2"))
    parser.add_argument("--target-tokens", type=int, default=32_000_000)
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run a fast ~100-doc streaming + tokenization + packing smoke test into dry-run dirs.",
    )
    args = parser.parse_args()

    out_dir = Path("data/tokenized_v2_dryrun") if args.dry_run else args.output_dir
    tok_dir = Path("checkpoints/tokenizer_v2_dryrun") if args.dry_run else args.tokenizer_dir

    stats = run_pipeline(
        processed_dir=args.processed_dir,
        output_dir=out_dir,
        tokenizer_dir=tok_dir,
        target_tokens=args.target_tokens,
        vocab_size=args.vocab_size,
        seed=args.seed,
        dry_run=args.dry_run,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
