"""Validation, deduplication (SHA-256 + MinHash LSH), voice hygiene, and stratified splitting."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from src.data_pipeline.schema import (
    DOC_TYPES,
    PERSONA_IDS,
    CorpusADoc,
    CorpusBConv,
)

# Forbidden AI-isms, modern slang/tech, and explicit terms
BANNED_PHRASES: tuple[str, ...] = (
    "as an ai",
    "as a language model",
    "certainly!",
    "i'd be happy to",
    "i would be happy to",
    "delve",
    "tapestry",
    "smartphone",
    "internet",
    "algorithm",
    "email",
    "wifi",
    "computer",
    "airplane",
    "television",
    "okay,",
    "awesome!",
    "literally",
    "basically",
    "fuck",
    "shit",
    "bitch",
    "cunt",
    "cock",
    "pussy",
    "rape",
    "non-consensual",
)

# Persona bleed rules: phrases that must NOT appear in a given persona's dialogue
PERSONA_FORBIDDEN_PHRASES: dict[str, tuple[str, ...]] = {
    "army_chief": ("my husband", "our marriage bed", "my lover", "your majesty's wife", "kiss me"),
    "advisor": ("my husband", "our marriage bed", "my lover", "kiss me"),
    "citizen": ("my husband", "our marriage bed", "my lover", "garden pavilion"),
    "wife": ("call me stranger", "velvet lantern parlor is my home"),
    "mistress": ("my husband", "as your queen"),
    "courtesan": ("my husband", "as your queen"),
}

_WORD_RE = re.compile(r"[a-z0-9']+")


def _normalize_text(text: str) -> str:
    return " ".join(text.lower().split())


def _word_shingles(text: str, k: int = 5) -> set[str]:
    words = _WORD_RE.findall(text.lower())
    if len(words) < k:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}


def _exact_jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class MinHashLSH:
    """Lightweight deterministic MinHash LSH for near-duplicate detection on 5-gram shingles."""

    def __init__(
        self,
        num_perm: int = 64,
        bands: int = 16,
        threshold: float = 0.80,
        seed: int = 1337,
    ) -> None:
        assert num_perm % bands == 0
        self.num_perm = num_perm
        self.bands = bands
        self.rows = num_perm // bands
        self.threshold = threshold
        self._prime = (1 << 61) - 1
        rng = random.Random(seed)
        self._a = [rng.randint(1, self._prime - 1) for _ in range(num_perm)]
        self._b = [rng.randint(0, self._prime - 1) for _ in range(num_perm)]
        self._buckets: list[dict[tuple[int, ...], list[int]]] = [
            defaultdict(list) for _ in range(bands)
        ]
        self._shingles: list[set[str]] = []

    def _signature(self, shingles: set[str]) -> list[int]:
        if not shingles:
            return [0] * self.num_perm
        # Hash each shingle once to 64-bit int
        h_vals = [
            int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "little")
            % self._prime
            for s in shingles
        ]
        sig: list[int] = []
        p = self._prime
        for a, b in zip(self._a, self._b):
            m = min((a * hv + b) % p for hv in h_vals)
            sig.append(m)
        return sig

    def is_duplicate_and_insert(self, text: str) -> bool:
        shingles = _word_shingles(text, k=5)
        sig = self._signature(shingles)
        candidates: set[int] = set()
        for band_idx in range(self.bands):
            start = band_idx * self.rows
            key = tuple(sig[start : start + self.rows])
            bucket = self._buckets[band_idx].get(key)
            if bucket:
                candidates.update(bucket)

        for cand_idx in candidates:
            if _exact_jaccard(shingles, self._shingles[cand_idx]) >= self.threshold:
                return True

        doc_idx = len(self._shingles)
        self._shingles.append(shingles)
        for band_idx in range(self.bands):
            start = band_idx * self.rows
            key = tuple(sig[start : start + self.rows])
            self._buckets[band_idx][key].append(doc_idx)
        return False


def check_voice_hygiene(text: str) -> str | None:
    """Return failing banned phrase if found, else None."""
    lowered = text.lower()
    for phrase in BANNED_PHRASES:
        if phrase in lowered:
            return phrase
    return None


def check_persona_bleed(persona_id: str, turns: list[dict[str, str]]) -> str | None:
    """Return failing bleed phrase if found for persona_id, else None."""
    forbidden = PERSONA_FORBIDDEN_PHRASES.get(persona_id, ())
    if not forbidden:
        return None
    combined = " ".join(t["text"].lower() for t in turns)
    for phrase in forbidden:
        if phrase in combined:
            return phrase
    return None


def _truncate_conv_to_word_budget(turns: list[dict[str, str]], max_words: int = 620) -> list[dict[str, str]]:
    """Truncate cleanly at complete (user, lecter) turn boundaries to stay <= ~900 tokens."""
    total = sum(len(t["text"].split()) for t in turns)
    if total <= max_words:
        return turns
    kept: list[dict[str, str]] = []
    running = 0
    for i in range(0, len(turns) - 1, 2):
        pair_words = len(turns[i]["text"].split()) + len(turns[i + 1]["text"].split())
        if running + pair_words > max_words and len(kept) >= 4:
            break
        kept.extend([turns[i], turns[i + 1]])
        running += pair_words
    return kept


def validate_corpus_a(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Validate, hygiene-check, and deduplicate Corpus A records."""
    stats: Counter[str] = Counter()
    seen_hashes: set[str] = set()
    lsh = MinHashLSH(threshold=0.80)
    valid: list[dict[str, Any]] = []

    for rec in records:
        stats["total_in"] += 1
        try:
            doc = CorpusADoc.model_validate(rec)
        except ValidationError:
            stats["rejected_schema"] += 1
            continue

        bad_phrase = check_voice_hygiene(doc.text)
        if bad_phrase is not None:
            stats["rejected_hygiene"] += 1
            continue

        norm = _normalize_text(doc.text)
        digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()
        if digest in seen_hashes:
            stats["dropped_exact_dup"] += 1
            continue

        if lsh.is_duplicate_and_insert(norm):
            stats["dropped_near_dup"] += 1
            continue

        seen_hashes.add(digest)
        valid.append(doc.model_dump())
        stats["kept"] += 1

    return valid, dict(stats)


def validate_corpus_b(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Validate, hygiene-check, persona-bleed-check, and deduplicate Corpus B conversations."""
    stats: Counter[str] = Counter()
    seen_hashes: set[str] = set()
    lsh = MinHashLSH(threshold=0.80)
    valid: list[dict[str, Any]] = []

    for rec in records:
        stats["total_in"] += 1
        rec_copy = dict(rec)
        if isinstance(rec_copy.get("turns"), list):
            rec_copy["turns"] = _truncate_conv_to_word_budget(rec_copy["turns"], max_words=620)
        try:
            conv = CorpusBConv.model_validate(rec_copy)
        except ValidationError:
            stats["rejected_schema"] += 1
            continue

        combined_text = "\n".join(t.text for t in conv.turns)
        bad_phrase = check_voice_hygiene(combined_text)
        if bad_phrase is not None:
            stats["rejected_hygiene"] += 1
            continue

        bleed = check_persona_bleed(conv.persona_id, [t.model_dump() for t in conv.turns])
        if bleed is not None:
            stats["rejected_bleed"] += 1
            continue

        norm = _normalize_text(f"{conv.persona_id} {conv.scene} {conv.mood} {combined_text}")
        digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()
        if digest in seen_hashes:
            stats["dropped_exact_dup"] += 1
            continue

        if lsh.is_duplicate_and_insert(norm):
            stats["dropped_near_dup"] += 1
            continue

        seen_hashes.add(digest)
        valid.append(conv.model_dump())
        stats["kept"] += 1

    return valid, dict(stats)


def split_corpus_a(
    docs: list[dict[str, Any]],
    val_ratio: float = 0.10,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Stratified 90/10 split of Corpus A by doc_type."""
    rng = random.Random(seed)
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for d in docs:
        by_type[d["doc_type"]].append(d)

    train: list[dict[str, Any]] = []
    val: list[dict[str, Any]] = []
    for dt in DOC_TYPES:
        items = list(by_type.get(dt, []))
        rng.shuffle(items)
        n_val = max(1, int(round(len(items) * val_ratio))) if len(items) >= 2 else 0
        val.extend(items[:n_val])
        train.extend(items[n_val:])

    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def split_corpus_b_stratified_no_topic_leakage(
    convs: list[dict[str, Any]],
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """90/5/5 train/val/test split stratified by persona_id with zero topic leakage across splits."""
    rng = random.Random(seed)
    by_persona: dict[str, dict[str, list[dict[str, Any]]]] = {
        p: defaultdict(list) for p in PERSONA_IDS
    }
    for c in convs:
        by_persona[c["persona_id"]][c["topic"]].append(c)

    train: list[dict[str, Any]] = []
    val: list[dict[str, Any]] = []
    test: list[dict[str, Any]] = []

    for p in PERSONA_IDS:
        topic_groups = list(by_persona[p].items())
        # Keep gold topics in train; split combinatorial topics cleanly by topic group
        gold_groups = [(t, items) for t, items in topic_groups if any(i["id"].startswith("conv_gold_") for i in items)]
        other_groups = [(t, items) for t, items in topic_groups if not any(i["id"].startswith("conv_gold_") for i in items)]
        rng.shuffle(other_groups)

        for _, items in gold_groups:
            train.extend(items)

        total_other = sum(len(items) for _, items in other_groups)
        target_val = max(1, int(round(total_other * 0.05)))
        target_test = max(1, int(round(total_other * 0.05)))

        val_count = 0
        test_count = 0
        for _, items in other_groups:
            if val_count < target_val:
                val.extend(items)
                val_count += len(items)
            elif test_count < target_test:
                test.extend(items)
                test_count += len(items)
            else:
                train.extend(items)

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return train, val, test


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _write_jsonl(records: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate, deduplicate, and split Corpus A & B.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    raw_a = _read_jsonl(args.raw_dir / "corpus_a_raw.jsonl")
    raw_b = _read_jsonl(args.raw_dir / "corpus_b_raw.jsonl")

    valid_a, stats_a = validate_corpus_a(raw_a)
    valid_b, stats_b = validate_corpus_b(raw_b)

    a_train, a_val = split_corpus_a(valid_a, val_ratio=0.10, seed=args.seed)
    b_train, b_val, b_test = split_corpus_b_stratified_no_topic_leakage(valid_b, seed=args.seed)

    _write_jsonl(a_train, args.processed_dir / "corpus_a_train.jsonl")
    _write_jsonl(a_val, args.processed_dir / "corpus_a_val.jsonl")
    _write_jsonl(b_train, args.processed_dir / "corpus_b_train.jsonl")
    _write_jsonl(b_val, args.processed_dir / "corpus_b_val.jsonl")
    _write_jsonl(b_test, args.processed_dir / "corpus_b_test.jsonl")

    persona_dist = Counter(c["persona_id"] for c in valid_b)
    summary = {
        "corpus_a_stats": stats_a,
        "corpus_b_stats": stats_b,
        "splits": {
            "corpus_a_train": len(a_train),
            "corpus_a_val": len(a_val),
            "corpus_b_train": len(b_train),
            "corpus_b_val": len(b_val),
            "corpus_b_test": len(b_test),
        },
        "persona_counts": dict(persona_dist),
    }
    (args.processed_dir / "validation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
