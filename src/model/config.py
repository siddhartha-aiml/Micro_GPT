"""Model configuration for LecterMicroGPT."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    """Hyperparameters for LecterMicroGPT decoder-only Transformer."""

    vocab_size: int = 4096
    max_seq_len: int = 512
    n_layers: int = 6
    d_model: int = 192
    n_heads: int = 6
    n_kv_heads: int = 6
    d_ff: int = 512
    dropout: float = 0.10
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6
    tie_embeddings: bool = True
    pad_token_id: int = 0

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})"
            )
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim ({self.head_dim}) must be even for RoPE")
        if self.vocab_size <= 0 or self.max_seq_len <= 0 or self.n_layers <= 0:
            raise ValueError("vocab_size, max_seq_len, and n_layers must be positive")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelConfig:
        normalized = dict(data)
        if "norm_eps" in normalized and "rms_norm_eps" not in normalized:
            normalized["rms_norm_eps"] = normalized["norm_eps"]
        valid_keys = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in normalized.items() if k in valid_keys}
        return cls(**filtered)

    @classmethod
    def from_yaml(cls, path: str | Path) -> ModelConfig:
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        if "model" in raw and isinstance(raw["model"], dict):
            raw = raw["model"]
        return cls.from_dict(raw)

    @classmethod
    def tiny(cls, **overrides: Any) -> ModelConfig:
        """~3.4M parameter debug/fast-local tier."""
        params: dict[str, Any] = dict(
            vocab_size=4096,
            max_seq_len=512,
            n_layers=6,
            d_model=192,
            n_heads=6,
            n_kv_heads=6,
            d_ff=512,
            dropout=0.10,
        )
        params.update(overrides)
        return cls(**params)

    @classmethod
    def small(cls, **overrides: Any) -> ModelConfig:
        """~16.5M parameter primary tier."""
        params: dict[str, Any] = dict(
            vocab_size=6144,
            max_seq_len=512,
            n_layers=8,
            d_model=384,
            n_heads=6,
            n_kv_heads=6,
            d_ff=1024,
            dropout=0.10,
        )
        params.update(overrides)
        return cls(**params)

    @classmethod
    def medium(cls, **overrides: Any) -> ModelConfig:
        """~46.8M parameter stretch tier."""
        params: dict[str, Any] = dict(
            vocab_size=8192,
            max_seq_len=1024,
            n_layers=12,
            d_model=512,
            n_heads=8,
            n_kv_heads=4,
            d_ff=1408,
            dropout=0.10,
        )
        params.update(overrides)
        return cls(**params)
