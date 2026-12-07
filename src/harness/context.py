"""Conversation state, exact prompt serialization, sliding-window budgeting, and KV-cache prefix tracking."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable
import uuid

from src.harness.sampler import SamplingConfig

VALID_PERSONAS: tuple[str, ...] = (
    "wife",
    "mistress",
    "courtesan",
    "army_chief",
    "advisor",
    "citizen",
)

VALID_MOODS: tuple[str, ...] = (
    "warm",
    "playful",
    "tense",
    "somber",
    "strategic",
    "guarded",
    "celebratory",
    "weary",
)

DEFAULT_SCENES: dict[str, str] = {
    "wife": "royal_chambers",
    "mistress": "garden_pavilion",
    "courtesan": "velvet_lantern_parlor",
    "army_chief": "war_tent",
    "advisor": "throne_room",
    "citizen": "market_square",
}

PERSONA_DISPLAY_NAMES: dict[str, str] = {
    "wife": "Queen Helena",
    "mistress": "Lady Lyra",
    "courtesan": "Companion of the Velvet Lantern",
    "army_chief": "General Thorne",
    "advisor": "Chancellor Vane",
    "citizen": "Citizen of Asguard",
}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class Turn:
    """A single dialogue turn."""

    speaker: str  # "user" | "lecter"
    text: str
    ts: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, str]:
        return {"speaker": self.speaker, "text": self.text, "ts": self.ts}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Turn":
        return cls(
            speaker=str(data["speaker"]),
            text=str(data["text"]),
            ts=str(data.get("ts") or utc_now_iso()),
        )


@dataclass
class SessionState:
    """Complete conversation state for a Lecter chat session."""

    session_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    persona_id: str = "wife"
    scene: str = "royal_chambers"
    mood: str = "tense"
    turns: list[Turn] = field(default_factory=list)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)

    @property
    def history(self) -> list[Turn]:
        """Alias for `turns` (matches specs/04_CHAT_HARNESS_SPEC.md)."""
        return self.turns

    @history.setter
    def history(self, value: list[Turn]) -> None:
        self.turns = value

    def touch(self) -> None:
        self.updated_at = utc_now_iso()

    def header_key(self) -> tuple[str, str, str]:
        return (self.persona_id, self.scene, self.mood)

    def add_turn(self, speaker: str, text: str) -> Turn:
        turn = Turn(speaker=speaker, text=text)
        self.turns.append(turn)
        self.touch()
        return turn

    def undo_last_exchange(self) -> list[Turn]:
        """Remove the most recent (user, lecter) exchange, or trailing turn."""
        removed: list[Turn] = []
        if not self.turns:
            return removed
        if self.turns[-1].speaker == "lecter":
            removed.append(self.turns.pop())
        if self.turns and self.turns[-1].speaker == "user":
            removed.append(self.turns.pop())
        removed.reverse()
        if removed:
            self.touch()
        return removed

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "persona_id": self.persona_id,
            "scene": self.scene,
            "mood": self.mood,
            "turns": [t.to_dict() for t in self.turns],
            "sampling": self.sampling.to_dict(),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SessionState":
        raw_turns = data.get("turns") or data.get("history") or []
        return cls(
            session_id=str(data.get("session_id") or uuid.uuid4().hex[:12]),
            persona_id=str(data.get("persona_id") or "wife"),
            scene=str(data.get("scene") or "royal_chambers"),
            mood=str(data.get("mood") or "tense"),
            turns=[Turn.from_dict(t) for t in raw_turns],
            sampling=SamplingConfig.from_dict(data.get("sampling")),
            created_at=str(data.get("created_at") or utc_now_iso()),
            updated_at=str(data.get("updated_at") or utc_now_iso()),
        )


# Spec alias
ChatSession = SessionState


@dataclass
class PromptPlan:
    """Result of sliding-window prompt assembly and KV-cache reuse analysis."""

    prompt_text: str
    prompt_ids: list[int]
    included_turns: int
    evicted_turns: int
    can_reuse_kv: bool
    kv_prefix_len: int
    prefill_ids: list[int]
    invalidation_reason: str | None = None


def format_state_header(persona_id: str, scene: str, mood: str) -> str:
    """Exact state header matching specs/01_DATASET_SPEC.md section 6."""
    return f"<|bos|><|persona|>{persona_id}<|scene|>{scene}<|mood|>{mood}\n"


def format_turn(speaker: str, text: str) -> str:
    """Exact single-turn serialization matching specs/01_DATASET_SPEC.md."""
    tag = "<|user|>" if speaker == "user" else "<|lecter|>"
    return f"{tag}{text}<|turn_end|>\n"


def format_generation_cue(user_text: str) -> str:
    """Format the newest user utterance plus Lecter's generation cue."""
    return f"<|user|>{user_text}<|turn_end|>\n<|lecter|>"


def _group_turn_pairs(turns: list[Turn]) -> list[list[Turn]]:
    """Group historical turns into complete `(user, lecter)` pairs."""
    pairs: list[list[Turn]] = []
    i = 0
    n = len(turns)
    while i < n:
        if (
            i + 1 < n
            and turns[i].speaker == "user"
            and turns[i + 1].speaker == "lecter"
        ):
            pairs.append([turns[i], turns[i + 1]])
            i += 2
        else:
            pairs.append([turns[i]])
            i += 1
    return pairs


class ContextManager:
    """Manages prompt serialization, sliding-window budgeting, and KV-cache reuse."""

    def __init__(self, max_seq_len: int = 512, default_reserve_gen: int = 128) -> None:
        self.max_seq_len = max_seq_len
        self.default_reserve_gen = default_reserve_gen
        self._cached_header: tuple[str, str, str] | None = None
        self._cached_token_ids: list[int] = []

    @property
    def cached_header(self) -> tuple[str, str, str] | None:
        return self._cached_header

    @property
    def cached_token_ids(self) -> list[int]:
        return list(self._cached_token_ids)

    def invalidate_cache(self) -> None:
        self._cached_header = None
        self._cached_token_ids = []

    def commit_cache(
        self, header: tuple[str, str, str], full_token_ids: list[int]
    ) -> None:
        """Record the exact token sequence currently stored in the engine KV-cache."""
        self._cached_header = header
        self._cached_token_ids = list(full_token_ids)

    def build_prompt(
        self,
        state: SessionState,
        user_text: str,
        encode_fn: Callable[[str], list[int]],
        max_seq_len: int | None = None,
        reserve_gen_tokens: int | None = None,
    ) -> PromptPlan:
        """Assemble prompt with pinned header, newest user turn, and sliding-window history.

        Walks backward through `state.turns` in complete `(user, lecter)` pairs,
        prepending pairs while total tokens <= `max_seq_len - reserve_gen_tokens`.
        """
        seq_limit = max_seq_len or self.max_seq_len
        reserve = (
            reserve_gen_tokens
            if reserve_gen_tokens is not None
            else min(state.sampling.max_new_tokens, self.default_reserve_gen)
        )
        # Ensure at least 64 tokens remain for prompt even on tiny test configs
        prompt_budget = max(seq_limit - reserve, min(64, seq_limit - 16))

        header_str = format_state_header(state.persona_id, state.scene, state.mood)
        header_ids = encode_fn(header_str)

        cue_prefix_ids = encode_fn("<|user|>")
        cue_suffix_ids = encode_fn("<|turn_end|>\n<|lecter|>")
        user_body_ids = encode_fn(user_text)

        # If the newest user turn alone overflows budget, trim its body tokens cleanly
        max_user_body = max(
            1, prompt_budget - len(header_ids) - len(cue_prefix_ids) - len(cue_suffix_ids)
        )
        if len(user_body_ids) > max_user_body:
            user_body_ids = user_body_ids[:max_user_body]

        newest_ids = cue_prefix_ids + user_body_ids + cue_suffix_ids
        newest_str = format_generation_cue(user_text)

        base_tokens = len(header_ids) + len(newest_ids)
        remaining_budget = max(0, prompt_budget - base_tokens)

        pairs = _group_turn_pairs(state.turns)
        selected_pairs: list[tuple[list[Turn], str, list[int]]] = []
        used_history_tokens = 0

        for pair in reversed(pairs):
            pair_str = "".join(format_turn(t.speaker, t.text) for t in pair)
            pair_ids = encode_fn(pair_str)
            if used_history_tokens + len(pair_ids) <= remaining_budget:
                selected_pairs.append((pair, pair_str, pair_ids))
                used_history_tokens += len(pair_ids)
            else:
                # Stop at the first pair that does not fit to preserve contiguous recency
                break

        selected_pairs.reverse()
        included_turns = sum(len(p[0]) for p in selected_pairs)
        evicted_turns = len(state.turns) - included_turns

        history_str = "".join(p[1] for p in selected_pairs)
        prompt_text = header_str + history_str + newest_str

        # Assemble exact token IDs (re-encode full string if no user truncation occurred
        # so BPE boundary merges match training serialization identically)
        if len(user_body_ids) == len(encode_fn(user_text)):
            prompt_ids = encode_fn(prompt_text)
            if len(prompt_ids) > prompt_budget:
                # Rare BPE boundary variance: fall back to concatenated IDs
                prompt_ids = (
                    header_ids
                    + [tid for _, _, pids in selected_pairs for tid in pids]
                    + newest_ids
                )
        else:
            prompt_ids = (
                header_ids
                + [tid for _, _, pids in selected_pairs for tid in pids]
                + newest_ids
            )

        # Analyze KV-cache prefix reuse vs. invalidation
        current_header = state.header_key()
        can_reuse_kv = False
        kv_prefix_len = 0
        prefill_ids = list(prompt_ids)
        invalidation_reason: str | None = None

        if self._cached_header is None or not self._cached_token_ids:
            invalidation_reason = "cold_cache"
        elif self._cached_header != current_header:
            invalidation_reason = "state_changed"
        elif evicted_turns > 0:
            invalidation_reason = "eviction"
        elif (
            len(self._cached_token_ids) < len(prompt_ids)
            and prompt_ids[: len(self._cached_token_ids)] == self._cached_token_ids
        ):
            can_reuse_kv = True
            kv_prefix_len = len(self._cached_token_ids)
            prefill_ids = prompt_ids[kv_prefix_len:]
        else:
            invalidation_reason = "prefix_mismatch"

        return PromptPlan(
            prompt_text=prompt_text,
            prompt_ids=prompt_ids,
            included_turns=included_turns,
            evicted_turns=evicted_turns,
            can_reuse_kv=can_reuse_kv,
            kv_prefix_len=kv_prefix_len,
            prefill_ids=prefill_ids,
            invalidation_reason=invalidation_reason,
        )
