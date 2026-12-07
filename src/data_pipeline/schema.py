"""Pydantic schemas and canonical serialization for Corpus A and Corpus B."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

PersonaId = Literal["wife", "mistress", "courtesan", "army_chief", "advisor", "citizen"]
Mood = Literal[
    "warm",
    "playful",
    "tense",
    "somber",
    "strategic",
    "guarded",
    "celebratory",
    "weary",
]
DocType = Literal[
    "war_journal",
    "chronicle",
    "royal_decree",
    "letter",
    "tavern_tale",
    "court_gossip",
]
Era = Literal[
    "siege_of_valen",
    "frostmarch_campaign",
    "winter_court",
    "harvest_feast",
]
Speaker = Literal["user", "lecter"]

PERSONA_IDS: tuple[str, ...] = (
    "wife",
    "mistress",
    "courtesan",
    "army_chief",
    "advisor",
    "citizen",
)
MOODS: tuple[str, ...] = (
    "warm",
    "playful",
    "tense",
    "somber",
    "strategic",
    "guarded",
    "celebratory",
    "weary",
)
DOC_TYPES: tuple[str, ...] = (
    "war_journal",
    "chronicle",
    "royal_decree",
    "letter",
    "tavern_tale",
    "court_gossip",
)
ERAS: tuple[str, ...] = (
    "siege_of_valen",
    "frostmarch_campaign",
    "winter_court",
    "harvest_feast",
)

_MARKDOWN_HEADER_RE = re.compile(r"(?m)^\s*#{1,6}\s+")


class CorpusADoc(BaseModel):
    """Schema for Corpus A (World Lore & Chronicles)."""

    id: str = Field(..., min_length=1)
    doc_type: DocType
    era: Era
    characters: list[str] = Field(..., min_length=1)
    text: str = Field(..., min_length=1)

    @field_validator("text")
    @classmethod
    def validate_text(cls, v: str) -> str:
        text = v.strip()
        if _MARKDOWN_HEADER_RE.search(text):
            raise ValueError("Corpus A text must not contain markdown headers")
        words = text.split()
        if not (80 <= len(words) <= 1200):
            raise ValueError(f"Corpus A text must be 80..1200 words, got {len(words)}")
        return text


class DialogueTurn(BaseModel):
    """Single turn inside a Corpus B conversation."""

    speaker: Speaker
    text: str = Field(..., min_length=1)

    @field_validator("text")
    @classmethod
    def validate_turn_text(cls, v: str) -> str:
        text = v.strip()
        words = text.split()
        if not (5 <= len(words) <= 180):
            raise ValueError(f"Turn text must be 5..180 words, got {len(words)}")
        return text


class CorpusBConv(BaseModel):
    """Schema for Corpus B (Multi-Turn Roleplay Dialogues)."""

    id: str = Field(..., min_length=1)
    persona_id: PersonaId
    interlocutor_name: str = Field(..., min_length=1)
    scene: str = Field(..., min_length=1)
    mood: Mood
    topic: str = Field(..., min_length=1)
    turns: list[DialogueTurn]

    @model_validator(mode="after")
    def validate_turns(self) -> CorpusBConv:
        n = len(self.turns)
        if not (4 <= n <= 14):
            raise ValueError(f"Conversation must have 4..14 turns, got {n}")
        if n % 2 != 0:
            raise ValueError(f"Conversation must have an even number of turns, got {n}")
        for idx, turn in enumerate(self.turns):
            expected = "user" if idx % 2 == 0 else "lecter"
            if turn.speaker != expected:
                raise ValueError(
                    f"Turn {idx} expected speaker '{expected}', got '{turn.speaker}'"
                )
        return self


def serialize_corpus_a(doc: CorpusADoc | dict) -> str:
    """Serialize a Corpus A document for Stage 1 pretraining."""
    if isinstance(doc, dict):
        doc_type = doc["doc_type"]
        text = doc["text"].strip()
    else:
        doc_type = doc.doc_type
        text = doc.text.strip()
    return f"<|bos|><|doc|>{doc_type}\n{text}<|eos|>"


def serialize_corpus_b(conv: CorpusBConv | dict) -> str:
    """Serialize a Corpus B conversation matching specs/01_DATASET_SPEC.md Section 6."""
    if isinstance(conv, dict):
        persona_id = conv["persona_id"]
        scene = conv["scene"]
        mood = conv["mood"]
        turns = conv["turns"]
    else:
        persona_id = conv.persona_id
        scene = conv.scene
        mood = conv.mood
        turns = conv.turns

    header = f"<|bos|><|persona|>{persona_id}<|scene|>{scene}<|mood|>{mood}\n"
    lines: list[str] = []
    for turn in turns:
        speaker = turn["speaker"] if isinstance(turn, dict) else turn.speaker
        text = (turn["text"] if isinstance(turn, dict) else turn.text).strip()
        tag = "<|user|>" if speaker == "user" else "<|lecter|>"
        lines.append(f"{tag}{text}<|turn_end|>")
    return header + "\n".join(lines) + "<|eos|>"
