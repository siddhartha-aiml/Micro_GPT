"""Self-describing checkpoint save/load utilities for LecterMicroGPT."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

import torch

from src.model.config import ModelConfig
from src.model.gpt import LecterMicroGPT


def compute_file_sha256(path: str | Path) -> str:
    """Return hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def save_checkpoint(
    path: str | Path,
    model: LecterMicroGPT,
    tokenizer_sha256: str,
    stage: str,
    step: int,
    tokens_seen: int = 0,
    best_val_loss: float | None = None,
    metrics: dict[str, Any] | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Atomically save a self-describing LecterMicroGPT checkpoint."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "model_config": model.config.to_dict(),
        "tokenizer_sha256": tokenizer_sha256,
        "stage": stage,
        "step": int(step),
        "tokens_seen": int(tokens_seen),
        "best_val_loss": float(best_val_loss) if best_val_loss is not None else None,
        "metrics": dict(metrics) if metrics is not None else {},
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if extra:
        payload["extra"] = dict(extra)

    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, out_path)
    return out_path


def load_checkpoint(
    path: str | Path,
    device: str | torch.device = "cpu",
    expected_tokenizer_sha256: str | None = None,
    strict: bool = True,
) -> tuple[LecterMicroGPT, dict[str, Any]]:
    """Load a LecterMicroGPT checkpoint and optionally verify tokenizer SHA-256.

    Returns:
        (model, metadata) where metadata contains model_config, tokenizer_sha256,
        stage, step, tokens_seen, best_val_loss, metrics, and optional optimizer_state_dict.
    """
    ckpt_path = Path(path)
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)

    stored_sha = payload.get("tokenizer_sha256", "")
    if expected_tokenizer_sha256 is not None and stored_sha != expected_tokenizer_sha256:
        raise ValueError(
            f"Tokenizer SHA-256 mismatch for {ckpt_path}: "
            f"checkpoint has '{stored_sha}', expected '{expected_tokenizer_sha256}'"
        )

    config = ModelConfig.from_dict(payload["model_config"])
    model = LecterMicroGPT(config)
    model.load_state_dict(payload["model_state_dict"], strict=strict)
    model.to(device)

    metadata: dict[str, Any] = {
        "model_config": payload["model_config"],
        "tokenizer_sha256": stored_sha,
        "stage": payload.get("stage", "unknown"),
        "step": payload.get("step", 0),
        "tokens_seen": payload.get("tokens_seen", 0),
        "best_val_loss": payload.get("best_val_loss"),
        "metrics": payload.get("metrics", {}),
    }
    if "optimizer_state_dict" in payload:
        metadata["optimizer_state_dict"] = payload["optimizer_state_dict"]
    if "extra" in payload:
        metadata["extra"] = payload["extra"]

    return model, metadata
