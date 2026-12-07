"""Tokenize and pack Corpus A + Corpus B into uint16 pretraining binaries and SFT JSONL files."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from src.data_pipeline.schema import serialize_corpus_a, serialize_corpus_b
from src.tokenizer.wrapper import EOS_ID, LECTER_ID, TURN_END_ID, LecterTokenizer


def compute_sft_labels(input_ids: list[int]) -> list[int]:
    """Mask all tokens with -100 except King Lecter's response tokens (after <|lecter|> through <|turn_end|>).

    Matches specs/03_TRAINING_AND_EVAL_SPEC.md Stage 2 assistant-only loss masking.
    """
    labels: list[int] = []
    in_lecter_turn = False
    for tok in input_ids:
        if tok == LECTER_ID:
            labels.append(-100)
            in_lecter_turn = True
        elif in_lecter_turn:
            labels.append(tok)
            if tok == TURN_END_ID:
                in_lecter_turn = False
        else:
            labels.append(-100)
    return labels


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def pack_pretrain_bin(
    corpus_a_records: list[dict[str, Any]],
    corpus_b_records: list[dict[str, Any]],
    tokenizer: LecterTokenizer,
    output_bin_path: Path,
    seed: int = 42,
) -> dict[str, int]:
    """Shuffle serialized Corpus A + Corpus B documents and write contiguous uint16 .bin."""
    rng = random.Random(seed)
    items: list[tuple[str, str]] = []
    for doc in corpus_a_records:
        items.append(("a", serialize_corpus_a(doc)))
    for conv in corpus_b_records:
        items.append(("b", serialize_corpus_b(conv)))
    rng.shuffle(items)

    all_ids: list[int] = []
    tokens_a = 0
    tokens_b = 0
    for kind, text in items:
        ids = tokenizer.encode(text, add_special_tokens=False)
        if not ids or ids[-1] != EOS_ID:
            ids.append(EOS_ID)
        all_ids.extend(ids)
        if kind == "a":
            tokens_a += len(ids)
        else:
            tokens_b += len(ids)

    arr = np.array(all_ids, dtype=np.uint16)
    output_bin_path.parent.mkdir(parents=True, exist_ok=True)
    arr.tofile(output_bin_path)

    return {
        "total_tokens": len(all_ids),
        "corpus_a_tokens": tokens_a,
        "corpus_b_tokens": tokens_b,
        "num_sequences": len(items),
    }


def pack_sft_jsonl(
    corpus_b_records: list[dict[str, Any]],
    tokenizer: LecterTokenizer,
    output_jsonl_path: Path,
) -> dict[str, Any]:
    """Serialize, tokenize, and assistant-mask Corpus B dialogues for Stage 2 SFT."""
    output_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    total_tokens = 0
    supervised_tokens = 0
    persona_counts: Counter[str] = Counter()

    with output_jsonl_path.open("w", encoding="utf-8") as f:
        for conv in corpus_b_records:
            text = serialize_corpus_b(conv)
            input_ids = tokenizer.encode(text, add_special_tokens=False)
            labels = compute_sft_labels(input_ids)

            total_tokens += len(input_ids)
            supervised_tokens += sum(1 for y in labels if y != -100)
            persona_counts[conv["persona_id"]] += 1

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
        "num_conversations": len(corpus_b_records),
        "total_tokens": total_tokens,
        "supervised_tokens": supervised_tokens,
        "persona_counts": dict(persona_counts),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Pack tokenized pretraining .bin and SFT .jsonl files.")
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--tokenized-dir", type=Path, default=Path("data/tokenized"))
    parser.add_argument("--tokenizer-path", type=Path, default=Path("checkpoints/tokenizer/tokenizer.json"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    tokenizer = LecterTokenizer.from_file(args.tokenizer_path)

    a_train = _read_jsonl(args.processed_dir / "corpus_a_train.jsonl")
    a_val = _read_jsonl(args.processed_dir / "corpus_a_val.jsonl")
    b_train = _read_jsonl(args.processed_dir / "corpus_b_train.jsonl")
    b_val = _read_jsonl(args.processed_dir / "corpus_b_val.jsonl")
    b_test = _read_jsonl(args.processed_dir / "corpus_b_test.jsonl")

    pt_train_stats = pack_pretrain_bin(
        a_train, b_train, tokenizer, args.tokenized_dir / "pretrain_train.bin", seed=args.seed
    )
    pt_val_stats = pack_pretrain_bin(
        a_val, b_val, tokenizer, args.tokenized_dir / "pretrain_val.bin", seed=args.seed + 1
    )

    sft_train_stats = pack_sft_jsonl(b_train, tokenizer, args.tokenized_dir / "sft_train.jsonl")
    sft_val_stats = pack_sft_jsonl(b_val, tokenizer, args.tokenized_dir / "sft_val.jsonl")
    sft_test_stats = pack_sft_jsonl(b_test, tokenizer, args.tokenized_dir / "sft_test.jsonl")

    stats = {
        "tokenizer_path": str(args.tokenizer_path),
        "tokenizer_vocab_size": tokenizer.vocab_size,
        "tokenizer_sha256": tokenizer.sha256,
        "pretrain_train": pt_train_stats,
        "pretrain_val": pt_val_stats,
        "sft_train": sft_train_stats,
        "sft_val": sft_val_stats,
        "sft_test": sft_test_stats,
    }
    stats_path = args.tokenized_dir / "dataset_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
