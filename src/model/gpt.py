"""LecterMicroGPT decoder-only Transformer model."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from src.model.config import ModelConfig
from src.model.layers import (
    KVCacheEntry,
    RMSNorm,
    TransformerBlock,
    precompute_rope_freqs,
)


class LecterMicroGPT(nn.Module):
    """From-scratch decoder-only Micro-GPT with Pre-RMSNorm, RoPE, SwiGLU, and KV-cache."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config

        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.emb_dropout = nn.Dropout(config.dropout)
        self.layers = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.n_layers)]
        )
        self.norm_f = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        if config.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        cos, sin = precompute_rope_freqs(
            head_dim=config.head_dim,
            max_seq_len=config.max_seq_len,
            theta=config.rope_theta,
        )
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize weights with N(0, 0.02) and 1/sqrt(2*n_layers) residual scaling."""
        resid_std = 0.02 / math.sqrt(2.0 * self.config.n_layers)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, RMSNorm):
                nn.init.ones_(module.weight)

        for block in self.layers:
            nn.init.normal_(block.attn.w_o.weight, mean=0.0, std=resid_std)
            nn.init.normal_(block.ffn.w_down.weight, mean=0.0, std=resid_std)

    def forward(
        self,
        input_ids: torch.Tensor,
        kv_cache: list[KVCacheEntry] | None = None,
        start_pos: int = 0,
    ) -> tuple[torch.Tensor, list[KVCacheEntry]]:
        """Forward pass with optional KV-cache and RoPE position offset.

        Args:
            input_ids: LongTensor of shape (B, T).
            kv_cache: Optional list of (k_cache, v_cache) per layer, each of shape
                (B, n_kv_heads, cache_len, head_dim).
            start_pos: Starting sequence position for RoPE offset.

        Returns:
            logits: Tensor of shape (B, T, vocab_size).
            new_kv_cache: List of updated (k_cache, v_cache) per layer.
        """
        _, seq_len = input_ids.shape
        end_pos = start_pos + seq_len
        if end_pos > self.config.max_seq_len:
            raise ValueError(
                f"Sequence end_pos ({end_pos}) exceeds max_seq_len ({self.config.max_seq_len})"
            )

        if kv_cache is not None and len(kv_cache) != self.config.n_layers:
            raise ValueError(
                f"Expected kv_cache of length {self.config.n_layers}, got {len(kv_cache)}"
            )

        cos = self.rope_cos[start_pos:end_pos]
        sin = self.rope_sin[start_pos:end_pos]

        x = self.emb_dropout(self.tok_emb(input_ids))
        new_kv_cache: list[KVCacheEntry] = []

        for idx, block in enumerate(self.layers):
            layer_cache = kv_cache[idx] if kv_cache is not None else None
            x, updated_cache = block(x, cos, sin, kv_cache=layer_cache)
            new_kv_cache.append(updated_cache)

        x = self.norm_f(x)
        logits = self.lm_head(x)
        return logits, new_kv_cache

    def num_parameters(self, non_embedding: bool = False) -> int:
        """Count unique trainable parameters (accounting for tied embeddings)."""
        seen: set[int] = set()
        total = 0
        for p in self.parameters():
            if id(p) not in seen:
                seen.add(id(p))
                total += p.numel()
        if non_embedding:
            total -= self.tok_emb.weight.numel()
        return total

    def configure_optimizers(
        self,
        weight_decay: float = 0.1,
        lr: float = 6e-4,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
    ) -> torch.optim.AdamW:
        """Create AdamW with decoupled weight decay (2D+ decayed, 1D non-decayed)."""
        decay_params: list[nn.Parameter] = []
        nodecay_params: list[nn.Parameter] = []
        seen: set[int] = set()

        for p in self.parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            if p.dim() >= 2:
                decay_params.append(p)
            else:
                nodecay_params.append(p)

        param_groups = [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ]
        return torch.optim.AdamW(param_groups, lr=lr, betas=betas, eps=eps)
