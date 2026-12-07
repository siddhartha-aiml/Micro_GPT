"""Tokenizer wrapper and fixed special-token registry for Lecter Micro-GPT."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Sequence

from tokenizers import Tokenizer

# Fixed Special Tokens (IDs 0..15) per specs/02_TOKENIZER_AND_MODEL_SPEC.md
SPECIAL_TOKENS: list[str] = [
    "<|pad|>",        # 0
    "<|bos|>",        # 1
    "<|eos|>",        # 2
    "<|doc|>",        # 3
    "<|persona|>",    # 4
    "<|scene|>",      # 5
    "<|mood|>",       # 6
    "<|user|>",       # 7
    "<|lecter|>",     # 8
    "<|turn_end|>",   # 9
    "<|reserved_0|>", # 10
    "<|reserved_1|>", # 11
    "<|reserved_2|>", # 12
    "<|reserved_3|>", # 13
    "<|reserved_4|>", # 14
    "<|reserved_5|>", # 15
]

PAD_ID: int = 0
BOS_ID: int = 1
EOS_ID: int = 2
DOC_ID: int = 3
PERSONA_ID: int = 4
SCENE_ID: int = 5
MOOD_ID: int = 6
USER_ID: int = 7
LECTER_ID: int = 8
TURN_END_ID: int = 9


def compute_file_sha256(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class LecterTokenizer:
    """Wrapper around HuggingFace `tokenizers.Tokenizer` with fixed special token verification."""

    def __init__(self, tokenizer: Tokenizer, path: str | Path | None = None) -> None:
        self._tokenizer = tokenizer
        self.path = Path(path) if path is not None else None
        self._sha256 = compute_file_sha256(self.path) if self.path and self.path.exists() else ""
        self._verify_special_tokens()

    def _verify_special_tokens(self) -> None:
        for expected_id, token in enumerate(SPECIAL_TOKENS):
            actual_id = self._tokenizer.token_to_id(token)
            if actual_id != expected_id:
                raise ValueError(
                    f"Special token mismatch for {token!r}: expected ID {expected_id}, got {actual_id}"
                )

    @classmethod
    def from_file(cls, path: str | Path) -> LecterTokenizer:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Tokenizer file not found: {p}")
        tok = Tokenizer.from_file(str(p))
        return cls(tok, path=p)

    @property
    def vocab_size(self) -> int:
        return self._tokenizer.get_vocab_size()

    @property
    def sha256(self) -> str:
        if not self._sha256:
            self._sha256 = hashlib.sha256(self._tokenizer.to_str().encode("utf-8")).hexdigest()
        return self._sha256

    @property
    def pad_id(self) -> int:
        return PAD_ID

    @property
    def bos_id(self) -> int:
        return BOS_ID

    @property
    def eos_id(self) -> int:
        return EOS_ID

    @property
    def doc_id(self) -> int:
        return DOC_ID

    @property
    def persona_id(self) -> int:
        return PERSONA_ID

    @property
    def scene_id(self) -> int:
        return SCENE_ID

    @property
    def mood_id(self) -> int:
        return MOOD_ID

    @property
    def user_id(self) -> int:
        return USER_ID

    @property
    def lecter_id(self) -> int:
        return LECTER_ID

    @property
    def turn_end_id(self) -> int:
        return TURN_END_ID

    @property
    def stop_token_ids(self) -> set[int]:
        return {TURN_END_ID, EOS_ID, USER_ID}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return self._tokenizer.encode(text, add_special_tokens=add_special_tokens).ids

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        return self._tokenizer.decode(list(ids), skip_special_tokens=skip_special_tokens)

    def token_to_id(self, token: str) -> int | None:
        return self._tokenizer.token_to_id(token)

    def id_to_token(self, token_id: int) -> str | None:
        return self._tokenizer.id_to_token(token_id)

    def decode_incremental(self, generated_ids: Sequence[int], prev_decoded: str) -> tuple[str, str]:
        """Decode incremental delta cleanly across multi-byte UTF-8 BPE tokens."""
        full = self.decode(generated_ids, skip_special_tokens=True)
        # Avoid emitting replacement character if a multi-byte sequence is incomplete
        if full.endswith("\ufffd"):
            return "", prev_decoded
        if full.startswith(prev_decoded):
            return full[len(prev_decoded):], full
        return full, full
