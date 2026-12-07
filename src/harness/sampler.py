"""Sampling pipeline and N-gram repetition loop breaker for Lecter Micro-GPT."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import torch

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
RESERVED_IDS = (10, 11, 12, 13, 14, 15)

# Mask all control/special tokens EXCEPT <|eos|> (2) and <|turn_end|> (9)
DEFAULT_BANNED_TOKEN_IDS: tuple[int, ...] = (
    PAD_ID,
    BOS_ID,
    DOC_ID,
    PERSONA_ID,
    SCENE_ID,
    MOOD_ID,
    USER_ID,
    LECTER_ID,
    *RESERVED_IDS,
)

# Hard-stop tokens during generation (normal stop + role-leak guard)
STOP_TOKEN_IDS: frozenset[int] = frozenset(
    {EOS_ID, TURN_END_ID, USER_ID, PERSONA_ID, BOS_ID}
)


@dataclass
class SamplingConfig:
    """Decoding and repetition-control configuration."""

    temperature: float = 0.75
    top_k: int = 40
    min_p: float = 0.05
    top_p: float = 0.90
    repetition_penalty: float = 1.12
    repetition_window: int = 64
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    max_new_tokens: int = 128
    seed: int | None = None
    banned_token_ids: tuple[int, ...] = DEFAULT_BANNED_TOKEN_IDS
    ngram_loop_n: int = 6
    ngram_loop_max_repeats: int = 2
    short_ngram_n: int = 4
    short_ngram_max_repeats: int = 3

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["banned_token_ids"] = list(self.banned_token_ids)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "SamplingConfig":
        if not data:
            return cls()
        kwargs: dict[str, Any] = {}
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        for key, value in data.items():
            if key in valid_fields and value is not None:
                if key == "banned_token_ids":
                    kwargs[key] = tuple(int(x) for x in value)
                else:
                    kwargs[key] = value
        return cls(**kwargs)


def has_ngram_loop(
    token_ids: Sequence[int],
    n: int = 6,
    max_repeats: int = 2,
) -> bool:
    """Return True if any n-gram appears at least `max_repeats` times."""
    if n <= 0 or max_repeats <= 1 or len(token_ids) < n * max_repeats:
        return False
    counts: dict[tuple[int, ...], int] = {}
    for i in range(len(token_ids) - n + 1):
        gram = tuple(token_ids[i : i + n])
        new_count = counts.get(gram, 0) + 1
        if new_count >= max_repeats:
            return True
        counts[gram] = new_count
    return False


class NgramLoopDetector:
    """Detects degenerate 6-gram (>=2x) or 4-gram (>=3x) repetition loops."""

    def __init__(
        self,
        ngram_n: int = 6,
        ngram_max_repeats: int = 2,
        short_ngram_n: int = 4,
        short_ngram_max_repeats: int = 3,
    ) -> None:
        self.ngram_n = ngram_n
        self.ngram_max_repeats = ngram_max_repeats
        self.short_ngram_n = short_ngram_n
        self.short_ngram_max_repeats = short_ngram_max_repeats

    def is_looping(self, generated_ids: Sequence[int]) -> bool:
        if has_ngram_loop(generated_ids, self.ngram_n, self.ngram_max_repeats):
            return True
        if has_ngram_loop(
            generated_ids, self.short_ngram_n, self.short_ngram_max_repeats
        ):
            return True
        return False


def _apply_banned_tokens(logits: torch.Tensor, banned_ids: Sequence[int]) -> None:
    vocab_size = logits.shape[-1]
    for tid in banned_ids:
        if 0 <= tid < vocab_size:
            logits[tid] = float("-inf")


def _apply_repetition_penalty(
    logits: torch.Tensor,
    recent_token_ids: Sequence[int],
    penalty: float,
    window: int,
) -> None:
    if penalty == 1.0 or not recent_token_ids:
        return
    vocab_size = logits.shape[-1]
    window_ids = recent_token_ids[-window:] if window > 0 else recent_token_ids
    for tid in set(window_ids):
        if 0 <= tid < vocab_size:
            val = logits[tid]
            if torch.isinf(val):
                continue
            if val > 0:
                logits[tid] = val / penalty
            else:
                logits[tid] = val * penalty


def _apply_frequency_presence_penalty(
    logits: torch.Tensor,
    recent_token_ids: Sequence[int],
    frequency_penalty: float,
    presence_penalty: float,
    window: int,
) -> None:
    if (frequency_penalty == 0.0 and presence_penalty == 0.0) or not recent_token_ids:
        return
    vocab_size = logits.shape[-1]
    window_ids = recent_token_ids[-window:] if window > 0 else recent_token_ids
    counts = Counter(window_ids)
    for tid, count in counts.items():
        if 0 <= tid < vocab_size and not torch.isinf(logits[tid]):
            logits[tid] = (
                logits[tid] - (frequency_penalty * count) - presence_penalty
            )


def _apply_top_k(logits: torch.Tensor, top_k: int) -> None:
    vocab_size = logits.shape[-1]
    if top_k <= 0 or top_k >= vocab_size:
        return
    top_vals, _ = torch.topk(logits, top_k)
    cutoff = top_vals[-1]
    logits[logits < cutoff] = float("-inf")


def _apply_min_p(logits: torch.Tensor, min_p: float) -> None:
    if min_p <= 0.0 or min_p >= 1.0:
        return
    probs = torch.softmax(logits, dim=-1)
    max_prob = probs.max()
    if torch.isnan(max_prob) or max_prob <= 0.0:
        return
    threshold = min_p * max_prob
    mask = probs < threshold
    # Always preserve the single highest-probability token
    best_idx = int(torch.argmax(logits).item())
    mask[best_idx] = False
    logits[mask] = float("-inf")


def _apply_top_p(logits: torch.Tensor, top_p: float) -> None:
    if top_p <= 0.0 or top_p >= 1.0:
        return
    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
    sorted_probs = torch.softmax(sorted_logits, dim=-1)
    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

    # Shift right so the first token pushing cumsum >= top_p is kept
    sorted_remove = cumulative_probs > top_p
    sorted_remove[1:] = sorted_remove[:-1].clone()
    sorted_remove[0] = False

    remove_indices = sorted_indices[sorted_remove]
    logits[remove_indices] = float("-inf")


def sample_next_token(
    logits: torch.Tensor,
    recent_token_ids: Sequence[int] = (),
    config: SamplingConfig | None = None,
    generator: torch.Generator | None = None,
) -> int:
    """Sample a single next token ID from 1D logits `(vocab_size,)`.

    Transform order:
      1. Banned control-token masking
      2. Repetition penalty (CTRL-style)
      3. Frequency & presence penalty
      4. Greedy shortcut if temperature <= 0.0
      5. Temperature scaling
      6. Top-K filtering
      7. Min-P filtering
      8. Top-P (nucleus) filtering
      9. Multinomial sampling
    """
    cfg = config or SamplingConfig()
    work = logits.detach().to(dtype=torch.float32).clone()
    if work.ndim != 1:
        work = work.reshape(-1)

    # 1. Banned control tokens
    if cfg.banned_token_ids:
        _apply_banned_tokens(work, cfg.banned_token_ids)

    # 2. Repetition penalty
    _apply_repetition_penalty(
        work, recent_token_ids, cfg.repetition_penalty, cfg.repetition_window
    )

    # 3. Frequency & presence penalty
    _apply_frequency_presence_penalty(
        work,
        recent_token_ids,
        cfg.frequency_penalty,
        cfg.presence_penalty,
        cfg.repetition_window,
    )

    # 4. Greedy decoding when temperature <= 0
    if cfg.temperature <= 0.0:
        return int(torch.argmax(work).item())

    # 5. Temperature scaling
    work = work / max(cfg.temperature, 1e-5)

    # 6. Top-K
    _apply_top_k(work, cfg.top_k)

    # 7. Min-P
    _apply_min_p(work, cfg.min_p)

    # 8. Top-P (Nucleus)
    _apply_top_p(work, cfg.top_p)

    # 9. Multinomial sample
    probs = torch.softmax(work, dim=-1)
    if torch.isnan(probs).any() or float(probs.sum().item()) <= 0.0:
        return int(torch.argmax(work).item())

    # torch.multinomial requires generator on the same device as probs
    if generator is not None and probs.device.type != "cpu":
        probs_cpu = probs.cpu()
        sampled = torch.multinomial(probs_cpu, num_samples=1, generator=generator)
    else:
        sampled = torch.multinomial(probs, num_samples=1, generator=generator)

    return int(sampled.item())
