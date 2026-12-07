"""Custom chat harness, inference engine, CLI, and HTTP/SSE server for Lecter Micro-GPT."""

from src.harness.context import (
    DEFAULT_SCENES,
    PERSONA_DISPLAY_NAMES,
    VALID_MOODS,
    VALID_PERSONAS,
    ChatSession,
    ContextManager,
    PromptPlan,
    SessionState,
    Turn,
    format_generation_cue,
    format_state_header,
    format_turn,
)
from src.harness.engine import GenerationStats, InferenceEngine, StreamEvent, select_device
from src.harness.hooks import HookManager, strip_control_tokens, trim_to_sentence_boundary
from src.harness.sampler import (
    DEFAULT_BANNED_TOKEN_IDS,
    STOP_TOKEN_IDS,
    NgramLoopDetector,
    SamplingConfig,
    has_ngram_loop,
    sample_next_token,
)
from src.harness.storage import SessionStore

__all__ = [
    "ChatSession",
    "ContextManager",
    "DEFAULT_BANNED_TOKEN_IDS",
    "DEFAULT_SCENES",
    "GenerationStats",
    "HookManager",
    "InferenceEngine",
    "NgramLoopDetector",
    "PERSONA_DISPLAY_NAMES",
    "PromptPlan",
    "STOP_TOKEN_IDS",
    "SamplingConfig",
    "SessionState",
    "SessionStore",
    "StreamEvent",
    "Turn",
    "VALID_MOODS",
    "VALID_PERSONAS",
    "format_generation_cue",
    "format_state_header",
    "format_turn",
    "has_ngram_loop",
    "sample_next_token",
    "select_device",
    "strip_control_tokens",
    "trim_to_sentence_boundary",
]
