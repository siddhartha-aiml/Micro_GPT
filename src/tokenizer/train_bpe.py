"""Train a custom Byte-Level BPE tokenizer on the Asguard corpora."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

from src.data_pipeline.schema import serialize_corpus_a, serialize_corpus_b
from src.tokenizer.wrapper import SPECIAL_TOKENS, LecterTokenizer, compute_file_sha256


def iter_serialized_texts(
    corpus_a_paths: Iterable[Path],
    corpus_b_paths: Iterable[Path],
) -> Iterable[str]:
    """Yield serialized strings from Corpus A and Corpus B JSONL files."""
    for p in corpus_a_paths:
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                yield serialize_corpus_a(json.loads(line))

    for p in corpus_b_paths:
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                yield serialize_corpus_b(json.loads(line))


def train_bpe_tokenizer(
    texts: Iterable[str],
    output_dir: str | Path,
    vocab_size: int = 4096,
    min_frequency: int = 3,
) -> tuple[Path, str]:
    """Train Byte-Level BPE tokenizer with fixed special tokens (IDs 0..15) and save artifacts."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = Tokenizer(models.BPE())
    tokenizer.normalizer = normalizers.NFC()
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )

    tokenizer.train_from_iterator(texts, trainer=trainer)

    tokenizer_path = out_dir / "tokenizer.json"
    tokenizer.save(str(tokenizer_path))

    # Verify via wrapper (checks exact special token IDs 0..15)
    wrapped = LecterTokenizer.from_file(tokenizer_path)
    sha256 = compute_file_sha256(tokenizer_path)

    meta = {
        "vocab_size": wrapped.vocab_size,
        "requested_vocab_size": vocab_size,
        "min_frequency": min_frequency,
        "special_tokens": {tok: idx for idx, tok in enumerate(SPECIAL_TOKENS)},
        "sha256": sha256,
        "tokenizer_path": str(tokenizer_path),
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    meta_path = out_dir / "tokenizer_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return tokenizer_path, sha256


def main() -> None:
    parser = argparse.ArgumentParser(description="Train custom Asguard Byte-Level BPE tokenizer.")
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=Path("data/processed"),
        help="Directory containing corpus_a_train.jsonl and corpus_b_train.jsonl",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("checkpoints/tokenizer"),
        help="Directory to write tokenizer.json and tokenizer_meta.json",
    )
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--min-frequency", type=int, default=3)
    args = parser.parse_args()

    corpus_a_paths = [args.processed_dir / "corpus_a_train.jsonl"]
    corpus_b_paths = [args.processed_dir / "corpus_b_train.jsonl"]

    texts = list(iter_serialized_texts(corpus_a_paths, corpus_b_paths))
    if not texts:
        raise RuntimeError(f"No training texts found in {args.processed_dir}")

    tok_path, sha256 = train_bpe_tokenizer(
        texts=texts,
        output_dir=args.output_dir,
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
    )
    print(f"Saved tokenizer to {tok_path} (vocab_size={args.vocab_size}, sha256={sha256})")


if __name__ == "__main__":
    main()
