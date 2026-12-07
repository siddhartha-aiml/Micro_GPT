"""KV-cached autoregressive inference engine with UTF-8 streaming for Lecter Micro-GPT."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import threading
import time
from typing import Any, Iterator

import torch

from src.harness.context import ContextManager, SessionState
from src.harness.hooks import HookManager, trim_to_sentence_boundary
from src.harness.sampler import (
    EOS_ID,
    STOP_TOKEN_IDS,
    TURN_END_ID,
    NgramLoopDetector,
    SamplingConfig,
    sample_next_token,
)
from src.model.checkpoint import load_checkpoint
from src.model.gpt import LecterMicroGPT
from src.tokenizer.wrapper import LecterTokenizer


def select_device(requested: str = "auto") -> torch.device:
    """Resolve requested compute device (`auto`, `cuda`, `mps`, `cpu`)."""
    req = (requested or "auto").lower()
    if req == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(req)


@dataclass
class GenerationStats:
    """Performance and decoding diagnostics for a single generated turn."""

    prompt_tokens: int
    prefill_tokens: int
    generated_tokens: int
    ttft_ms: float
    total_ms: float
    tokens_per_sec: float
    stop_reason: str
    kv_cache_reused: bool
    evicted_turns: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class StreamEvent:
    """Incremental streaming event emitted by `InferenceEngine.stream_reply`."""

    delta: str
    done: bool = False
    text: str = ""
    stats: GenerationStats | None = None


class InferenceEngine:
    """Manages model weights, tokenizer integrity, KV-caches, and streaming decoding."""

    def __init__(
        self,
        model: LecterMicroGPT,
        tokenizer: LecterTokenizer,
        device: str | torch.device = "cpu",
        metadata: dict[str, Any] | None = None,
        checkpoint_path: str | Path | None = None,
        tokenizer_path: str | Path | None = None,
        hooks: HookManager | None = None,
    ) -> None:
        self.device = torch.device(device) if isinstance(device, str) else device
        self.model = model.to(self.device)
        self.model.eval()
        self.tokenizer = tokenizer
        self.metadata = dict(metadata or {})
        self.checkpoint_path = str(checkpoint_path) if checkpoint_path else None
        self.tokenizer_path = str(tokenizer_path) if tokenizer_path else None
        self.hooks = hooks or HookManager()

        self._lock = threading.Lock()
        self._session_contexts: dict[str, ContextManager] = {}
        self._session_kv_caches: dict[str, Any] = {}

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        tokenizer_path: str | Path = "checkpoints/tokenizer/tokenizer.json",
        device: str = "auto",
        hooks: HookManager | None = None,
    ) -> "InferenceEngine":
        """Load checkpoint and tokenizer, enforcing exact tokenizer SHA-256 match."""
        resolved_device = select_device(device)
        tokenizer = LecterTokenizer.from_file(tokenizer_path)
        model, metadata = load_checkpoint(
            checkpoint_path,
            device=resolved_device,
            expected_tokenizer_sha256=tokenizer.sha256,
        )
        return cls(
            model=model,
            tokenizer=tokenizer,
            device=resolved_device,
            metadata=metadata,
            checkpoint_path=checkpoint_path,
            tokenizer_path=tokenizer_path,
            hooks=hooks,
        )

    @property
    def max_seq_len(self) -> int:
        return int(self.model.config.max_seq_len)

    def _get_context_manager(self, session_id: str) -> ContextManager:
        ctx = self._session_contexts.get(session_id)
        if ctx is None:
            ctx = ContextManager(max_seq_len=self.max_seq_len)
            self._session_contexts[session_id] = ctx
        return ctx

    def invalidate_session_cache(self, session_id: str) -> None:
        """Drop cached KV tensors and prefix state for `session_id`."""
        with self._lock:
            ctx = self._session_contexts.get(session_id)
            if ctx is not None:
                ctx.invalidate_cache()
            self._session_kv_caches.pop(session_id, None)

    def info(self) -> dict[str, Any]:
        """Return model, checkpoint, and runtime diagnostics (used by /health)."""
        return {
            "status": "ok",
            "device": str(self.device),
            "model_config": self.model.config.to_dict(),
            "num_parameters": self.model.num_parameters(),
            "vocab_size": self.tokenizer.vocab_size,
            "tokenizer_sha256": self.tokenizer.sha256,
            "checkpoint_path": self.checkpoint_path,
            "stage": self.metadata.get("stage", "unknown"),
            "step": self.metadata.get("step", 0),
            "tokens_seen": self.metadata.get("tokens_seen", 0),
            "best_val_loss": self.metadata.get("best_val_loss"),
        }

    def stream_reply(
        self,
        state: SessionState,
        user_text: str,
        sampling_override: SamplingConfig | None = None,
        record_turns: bool = True,
    ) -> Iterator[StreamEvent]:
        """Stream Lecter's reply as clean UTF-8 deltas, yielding a final done event."""
        sampling = sampling_override or state.sampling
        clean_user_text = self.hooks.run_pre(user_text, state)

        t_start = time.perf_counter()
        ttft_ms: float | None = None

        with self._lock:
            ctx = self._get_context_manager(state.session_id)
            plan = ctx.build_prompt(
                state=state,
                user_text=clean_user_text,
                encode_fn=self.tokenizer.encode,
                max_seq_len=self.max_seq_len,
                reserve_gen_tokens=min(sampling.max_new_tokens, self.max_seq_len // 2),
            )

            kv_cache = None
            start_pos = 0
            prefill_ids = plan.prompt_ids
            reused_kv = False

            if plan.can_reuse_kv and state.session_id in self._session_kv_caches:
                kv_cache = self._session_kv_caches[state.session_id]
                start_pos = plan.kv_prefix_len
                prefill_ids = plan.prefill_ids
                reused_kv = True
            else:
                self._session_kv_caches.pop(state.session_id, None)
                ctx.invalidate_cache()

            generator: torch.Generator | None = None
            if sampling.seed is not None:
                generator = torch.Generator(device="cpu")
                generator.manual_seed(int(sampling.seed))

            loop_detector = NgramLoopDetector(
                ngram_n=sampling.ngram_loop_n,
                ngram_max_repeats=sampling.ngram_loop_max_repeats,
                short_ngram_n=sampling.short_ngram_n,
                short_ngram_max_repeats=sampling.short_ngram_max_repeats,
            )

            generated_ids: list[int] = []
            prev_decoded = ""
            stop_reason = "max_new_tokens"
            hit_loop = False
            stopped_token_id: int | None = None

            with torch.inference_mode():
                # 1. Prefill phase
                prefill_tensor = torch.tensor(
                    [prefill_ids], dtype=torch.long, device=self.device
                )
                logits, kv_cache = self.model(
                    prefill_tensor, kv_cache=kv_cache, start_pos=start_pos
                )
                next_logits = logits[0, -1, :]
                cur_pos = len(plan.prompt_ids)

                max_steps = min(
                    max(1, int(sampling.max_new_tokens)),
                    max(0, self.max_seq_len - cur_pos),
                )
                if max_steps == 0:
                    stop_reason = "max_seq_len"

                # 2. Autoregressive decode phase
                recent_ids = list(plan.prompt_ids)
                for _ in range(max_steps):
                    next_tid = sample_next_token(
                        next_logits,
                        recent_token_ids=recent_ids,
                        config=sampling,
                        generator=generator,
                    )

                    if next_tid in STOP_TOKEN_IDS:
                        stopped_token_id = next_tid
                        if next_tid == TURN_END_ID:
                            stop_reason = "turn_end"
                        elif next_tid == EOS_ID:
                            stop_reason = "eos"
                        else:
                            stop_reason = "role_leak"
                        break

                    generated_ids.append(next_tid)
                    recent_ids.append(next_tid)

                    if loop_detector.is_looping(generated_ids):
                        hit_loop = True
                        stop_reason = "loop_breaker"
                        break

                    delta, prev_decoded = self.tokenizer.decode_incremental(
                        generated_ids, prev_decoded
                    )
                    if delta:
                        if ttft_ms is None:
                            ttft_ms = (time.perf_counter() - t_start) * 1000.0
                        yield StreamEvent(delta=delta, done=False)

                    if cur_pos >= self.max_seq_len:
                        stop_reason = "max_seq_len"
                        break

                    step_tensor = torch.tensor(
                        [[next_tid]], dtype=torch.long, device=self.device
                    )
                    logits, kv_cache = self.model(
                        step_tensor, kv_cache=kv_cache, start_pos=cur_pos
                    )
                    next_logits = logits[0, -1, :]
                    cur_pos += 1

                # Advance KV-cache by <|turn_end|> when stopped cleanly so next turn can reuse prefix
                raw_text = self.tokenizer.decode(
                    generated_ids, skip_special_tokens=True
                )
                if hit_loop:
                    raw_text = trim_to_sentence_boundary(raw_text)

                final_text = self.hooks.run_post(raw_text, state)

                can_commit_cache = (
                    not hit_loop
                    and stop_reason in ("turn_end", "eos")
                    and final_text == raw_text
                    and cur_pos < self.max_seq_len
                )
                if can_commit_cache and stopped_token_id == TURN_END_ID:
                    end_tensor = torch.tensor(
                        [[TURN_END_ID]], dtype=torch.long, device=self.device
                    )
                    _, kv_cache = self.model(
                        end_tensor, kv_cache=kv_cache, start_pos=cur_pos
                    )
                    cached_ids = plan.prompt_ids + generated_ids + [TURN_END_ID]
                    self._session_kv_caches[state.session_id] = kv_cache
                    ctx.commit_cache(state.header_key(), cached_ids)
                else:
                    self._session_kv_caches.pop(state.session_id, None)
                    ctx.invalidate_cache()

            if record_turns:
                state.add_turn("user", clean_user_text)
                state.add_turn("lecter", final_text)

            total_ms = (time.perf_counter() - t_start) * 1000.0
            if ttft_ms is None:
                ttft_ms = total_ms
            gen_count = len(generated_ids)
            tok_per_sec = (gen_count / (total_ms / 1000.0)) if total_ms > 0 else 0.0

            stats = GenerationStats(
                prompt_tokens=len(plan.prompt_ids),
                prefill_tokens=len(prefill_ids),
                generated_tokens=gen_count,
                ttft_ms=round(ttft_ms, 2),
                total_ms=round(total_ms, 2),
                tokens_per_sec=round(tok_per_sec, 2),
                stop_reason=stop_reason,
                kv_cache_reused=reused_kv,
                evicted_turns=plan.evicted_turns,
            )

            yield StreamEvent(delta="", done=True, text=final_text, stats=stats)

    def generate_reply(
        self,
        state: SessionState,
        user_text: str,
        sampling_override: SamplingConfig | None = None,
        record_turns: bool = True,
    ) -> tuple[str, GenerationStats]:
        """Non-streaming convenience wrapper returning `(reply_text, stats)`."""
        final_text = ""
        final_stats: GenerationStats | None = None
        for event in self.stream_reply(
            state=state,
            user_text=user_text,
            sampling_override=sampling_override,
            record_turns=record_turns,
        ):
            if event.done:
                final_text = event.text
                final_stats = event.stats
        assert final_stats is not None
        return final_text, final_stats
