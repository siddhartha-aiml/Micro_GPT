"""Pre- and post-generation guardrail hooks for the Lecter chat harness."""

from __future__ import annotations

import re
from typing import Any, Callable

PreHook = Callable[[str, Any], str]
PostHook = Callable[[str, Any], str]

CONTROL_TOKEN_RE = re.compile(r"<\|[a-zA-Z0-9_]+\|>")
ROLE_LEAK_MARKERS: tuple[str, ...] = (
    "<|user|>",
    "<|persona|>",
    "<|bos|>",
    "<|scene|>",
    "<|mood|>",
    "<|doc|>",
    "<|lecter|>",
    "<|turn_end|>",
    "<|eos|>",
)


def trim_to_sentence_boundary(text: str) -> str:
    """Trim text back to the last complete sentence boundary (., ?, !).

    Used when generation hits an N-gram repetition loop or max_new_tokens
    mid-sentence. Falls back to stripped text if no clean boundary exists.
    """
    stripped = text.strip()
    if not stripped:
        return ""
    matches = list(re.finditer(r'[.!?](?:["\'\u201d\u2019])?(?=\s|$)', stripped))
    if not matches:
        return stripped
    last_end = matches[-1].end()
    trimmed = stripped[:last_end].strip()
    return trimmed if trimmed else stripped


def strip_control_tokens(text: str) -> str:
    """Remove any special `<|...|>` control tags from text."""
    return CONTROL_TOKEN_RE.sub("", text)


def default_pre_hook(user_text: str, state: Any) -> str:
    """Sanitize user input so control tokens cannot inject prompt headers."""
    cleaned = strip_control_tokens(user_text)
    return cleaned.strip()


def default_post_hook(response_text: str, state: Any) -> str:
    """Truncate on any leaked role marker and strip stray control tokens."""
    out = response_text
    earliest_idx: int | None = None
    for marker in ROLE_LEAK_MARKERS:
        idx = out.find(marker)
        if idx != -1 and (earliest_idx is None or idx < earliest_idx):
            earliest_idx = idx
    if earliest_idx is not None:
        out = out[:earliest_idx]
    out = strip_control_tokens(out)
    # Collapse excessive newlines while preserving paragraph rhythm
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


class HookManager:
    """Pluggable pipeline of pre- and post-generation text hooks."""

    def __init__(
        self,
        pre_hooks: list[PreHook] | None = None,
        post_hooks: list[PostHook] | None = None,
        include_defaults: bool = True,
    ) -> None:
        self.pre_hooks: list[PreHook] = []
        self.post_hooks: list[PostHook] = []
        if include_defaults:
            self.pre_hooks.append(default_pre_hook)
            self.post_hooks.append(default_post_hook)
        if pre_hooks:
            self.pre_hooks.extend(pre_hooks)
        if post_hooks:
            self.post_hooks.extend(post_hooks)

    def register_pre_hook(self, hook: PreHook) -> None:
        self.pre_hooks.append(hook)

    def register_post_hook(self, hook: PostHook) -> None:
        self.post_hooks.append(hook)

    def run_pre(self, user_text: str, state: Any) -> str:
        text = user_text
        for hook in self.pre_hooks:
            text = hook(text, state)
        return text

    def run_post(self, response_text: str, state: Any) -> str:
        text = response_text
        for hook in self.post_hooks:
            text = hook(text, state)
        return text
