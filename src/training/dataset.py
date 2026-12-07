"""Datasets and label-masking utilities for Stage 1 Pretraining and Stage 2 SFT."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

# Fixed special token IDs (0..15) per specs/02_TOKENIZER_AND_MODEL_SPEC.md
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
DOC_ID = 3
PERSONA_ID = 4
SCENE_ID = 5
MOOD_ID = 6
USER_ID = 7
LECTER_ID = 8
TURN_END_ID = 9

PERSONAS = ("wife", "mistress", "courtesan", "army_chief", "advisor", "citizen")


class PretrainMemmapDataset(Dataset):
    """Memory-mapped uint16 packed token stream dataset for Stage 1 Causal LM."""

    def __init__(
        self,
        bin_path: str | Path,
        seq_len: int = 512,
        stride: int | None = None,
    ) -> None:
        self.bin_path = Path(bin_path)
        self.seq_len = int(seq_len)
        self.stride = int(stride) if stride is not None else self.seq_len

        if not self.bin_path.exists():
            raise FileNotFoundError(f"Pretrain binary file not found: {self.bin_path}")

        self.data = np.memmap(self.bin_path, dtype=np.uint16, mode="r")
        self.total_tokens = len(self.data)
        if self.total_tokens < self.seq_len + 1:
            raise ValueError(
                f"Pretrain file {self.bin_path} has only {self.total_tokens} tokens, "
                f"need at least seq_len + 1 ({self.seq_len + 1})"
            )
        self.num_samples = (self.total_tokens - self.seq_len - 1) // self.stride + 1

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = idx * self.stride
        chunk = self.data[start : start + self.seq_len + 1].astype(np.int64)
        x = torch.from_numpy(chunk[:-1].copy())
        y = torch.from_numpy(chunk[1:].copy())
        y[y == PAD_ID] = -100
        return x, y


def build_sft_labels(
    token_ids: list[int],
    lecter_id: int = LECTER_ID,
    turn_end_id: int = TURN_END_ID,
    pad_id: int = PAD_ID,
) -> list[int]:
    """Build assistant-only target labels aligned with token_ids.

    Unmasks strictly tokens inside King Lecter's turns: from the token immediately
    after `<|lecter|>` through and including `<|turn_end|>`. All header tokens,
    `<|user|>` turns, `<|lecter|>` itself, `<|eos|>`, and `<|pad|>` are masked to -100.
    """
    labels = [-100] * len(token_ids)
    in_lecter = False
    for i, tok in enumerate(token_ids):
        if tok == lecter_id:
            in_lecter = True
            labels[i] = -100
        elif in_lecter:
            if tok != pad_id:
                labels[i] = tok
            if tok == turn_end_id:
                in_lecter = False
    return labels


def serialize_conversation(record: dict[str, Any]) -> str:
    """Serialize a Corpus B conversation record per specs/01_DATASET_SPEC.md."""
    header = (
        f"<|bos|><|persona|>{record['persona_id']}"
        f"<|scene|>{record['scene']}<|mood|>{record['mood']}\n"
    )
    lines = []
    for turn in record["turns"]:
        speaker = turn["speaker"]
        tag = "<|user|>" if speaker == "user" else "<|lecter|>"
        lines.append(f"{tag}{turn['text']}<|turn_end|>")
    return header + "\n".join(lines) + "<|eos|>"


class SFTDataset(Dataset):
    """Dialogue SFT dataset with assistant-only loss masking."""

    def __init__(
        self,
        jsonl_path: str | Path,
        max_seq_len: int = 512,
        tokenizer: Any | None = None,
    ) -> None:
        self.jsonl_path = Path(jsonl_path)
        self.max_seq_len = int(max_seq_len)
        if not self.jsonl_path.exists():
            raise FileNotFoundError(f"SFT JSONL file not found: {self.jsonl_path}")

        self.samples: list[dict[str, Any]] = []
        with open(self.jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                persona_id = rec.get("persona_id", "unknown")

                if "input_ids" in rec:
                    token_ids = [int(t) for t in rec["input_ids"]]
                elif tokenizer is not None:
                    text = rec.get("text") or serialize_conversation(rec)
                    enc = tokenizer.encode(text)
                    token_ids = enc.ids if hasattr(enc, "ids") else list(enc)
                else:
                    raise ValueError(
                        f"Record in {self.jsonl_path} lacks 'input_ids' and no tokenizer was provided"
                    )

                # Truncate to max_seq_len + 1 so shifted (x, y) have length <= max_seq_len
                if len(token_ids) > self.max_seq_len + 1:
                    token_ids = token_ids[: self.max_seq_len + 1]
                if len(token_ids) < 2:
                    continue

                labels = build_sft_labels(token_ids)
                x = token_ids[:-1]
                y = labels[1:]

                # Skip samples with zero supervised Lecter tokens after truncation
                if not any(lbl != -100 for lbl in y):
                    continue

                self.samples.append(
                    {
                        "input_ids": x,
                        "labels": y,
                        "persona_id": persona_id,
                    }
                )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.samples[idx]


def sft_collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Dynamically pad a batch of SFT samples to the longest sequence in the batch."""
    max_len = max(len(item["input_ids"]) for item in batch)
    bsz = len(batch)

    input_ids = torch.full((bsz, max_len), PAD_ID, dtype=torch.long)
    labels = torch.full((bsz, max_len), -100, dtype=torch.long)
    personas: list[str] = []

    for i, item in enumerate(batch):
        seq_len = len(item["input_ids"])
        input_ids[i, :seq_len] = torch.tensor(item["input_ids"], dtype=torch.long)
        labels[i, :seq_len] = torch.tensor(item["labels"], dtype=torch.long)
        personas.append(item["persona_id"])

    return {
        "input_ids": input_ids,
        "labels": labels,
        "persona_ids": personas,
    }
