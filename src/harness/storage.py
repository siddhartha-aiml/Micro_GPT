"""SQLite + JSON session persistence for the Lecter chat harness."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
from typing import Any
import uuid

from src.harness.context import (
    DEFAULT_SCENES,
    SessionState,
    Turn,
    utc_now_iso,
)
from src.harness.sampler import SamplingConfig


class SessionStore:
    """Lightweight SQLite session store with JSON export/import."""

    def __init__(self, db_path: str | Path = "data/sessions.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    persona_id TEXT NOT NULL,
                    scene TEXT NOT NULL,
                    mood TEXT NOT NULL,
                    sampling_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    turn_idx INTEGER NOT NULL,
                    speaker TEXT NOT NULL,
                    text TEXT NOT NULL,
                    ts TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_turns_session
                ON turns(session_id, turn_idx);
                """
            )

    def create_session(
        self,
        persona_id: str = "wife",
        scene: str | None = None,
        mood: str = "tense",
        session_id: str | None = None,
        sampling: SamplingConfig | None = None,
    ) -> SessionState:
        resolved_scene = scene or DEFAULT_SCENES.get(persona_id, "royal_chambers")
        state = SessionState(
            session_id=session_id or uuid.uuid4().hex[:12],
            persona_id=persona_id,
            scene=resolved_scene,
            mood=mood,
            turns=[],
            sampling=sampling or SamplingConfig(),
        )
        self.save_session(state)
        return state

    def save_session(self, state: SessionState) -> None:
        state.touch()
        sampling_json = json.dumps(state.sampling.to_dict())
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO sessions (
                    session_id, persona_id, scene, mood, sampling_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    persona_id = excluded.persona_id,
                    scene = excluded.scene,
                    mood = excluded.mood,
                    sampling_json = excluded.sampling_json,
                    updated_at = excluded.updated_at
                """,
                (
                    state.session_id,
                    state.persona_id,
                    state.scene,
                    state.mood,
                    sampling_json,
                    state.created_at,
                    state.updated_at,
                ),
            )
            conn.execute(
                "DELETE FROM turns WHERE session_id = ?", (state.session_id,)
            )
            conn.executemany(
                """
                INSERT INTO turns (session_id, turn_idx, speaker, text, ts)
                VALUES (?, ?, ?, ?, ?)
                """,
                [
                    (state.session_id, idx, turn.speaker, turn.text, turn.ts)
                    for idx, turn in enumerate(state.turns)
                ],
            )

    def load_session(self, session_id: str) -> SessionState | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
            if row is None:
                return None
            turn_rows = conn.execute(
                "SELECT speaker, text, ts FROM turns WHERE session_id = ? ORDER BY turn_idx ASC",
                (session_id,),
            ).fetchall()

        turns = [
            Turn(speaker=r["speaker"], text=r["text"], ts=r["ts"]) for r in turn_rows
        ]
        sampling = SamplingConfig.from_dict(json.loads(row["sampling_json"]))
        return SessionState(
            session_id=row["session_id"],
            persona_id=row["persona_id"],
            scene=row["scene"],
            mood=row["mood"],
            turns=turns,
            sampling=sampling,
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def list_sessions(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    s.session_id,
                    s.persona_id,
                    s.scene,
                    s.mood,
                    s.created_at,
                    s.updated_at,
                    COUNT(t.id) AS turn_count
                FROM sessions s
                LEFT JOIN turns t ON s.session_id = t.session_id
                GROUP BY s.session_id
                ORDER BY s.updated_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def delete_session(self, session_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM sessions WHERE session_id = ?", (session_id,)
            )
            return cur.rowcount > 0

    def append_turn(
        self,
        session_id: str,
        speaker: str,
        text: str,
        ts: str | None = None,
    ) -> Turn:
        turn = Turn(speaker=speaker, text=text, ts=ts or utc_now_iso())
        now = utc_now_iso()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COALESCE(MAX(turn_idx), -1) AS max_idx FROM turns WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            next_idx = int(row["max_idx"]) + 1
            conn.execute(
                """
                INSERT INTO turns (session_id, turn_idx, speaker, text, ts)
                VALUES (?, ?, ?, ?, ?)
                """,
                (session_id, next_idx, turn.speaker, turn.text, turn.ts),
            )
            conn.execute(
                "UPDATE sessions SET updated_at = ? WHERE session_id = ?",
                (now, session_id),
            )
        return turn

    def update_state(
        self,
        session_id: str,
        persona_id: str | None = None,
        scene: str | None = None,
        mood: str | None = None,
        sampling: SamplingConfig | None = None,
    ) -> SessionState | None:
        state = self.load_session(session_id)
        if state is None:
            return None
        if persona_id is not None:
            state.persona_id = persona_id
        if scene is not None:
            state.scene = scene
        if mood is not None:
            state.mood = mood
        if sampling is not None:
            state.sampling = sampling
        self.save_session(state)
        return state

    def branch_session(
        self,
        session_id: str,
        up_to_turn: int | None = None,
        new_session_id: str | None = None,
        persona_id: str | None = None,
        scene: str | None = None,
        mood: str | None = None,
    ) -> SessionState | None:
        """Fork an existing session from turn `up_to_turn` (exclusive) into a new session."""
        source = self.load_session(session_id)
        if source is None:
            return None
        sliced_turns = (
            list(source.turns[:up_to_turn])
            if up_to_turn is not None
            else list(source.turns)
        )
        now = utc_now_iso()
        branched = SessionState(
            session_id=new_session_id or uuid.uuid4().hex[:12],
            persona_id=persona_id or source.persona_id,
            scene=scene or source.scene,
            mood=mood or source.mood,
            turns=sliced_turns,
            sampling=SamplingConfig.from_dict(source.sampling.to_dict()),
            created_at=now,
            updated_at=now,
        )
        self.save_session(branched)
        return branched

    def export_json(
        self,
        session_id: str,
        output_path: str | Path | None = None,
    ) -> dict[str, Any]:
        state = self.load_session(session_id)
        if state is None:
            raise KeyError(f"Session '{session_id}' not found")
        payload = state.to_dict()
        if output_path is not None:
            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return payload

    def import_json(self, path: str | Path) -> SessionState:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        state = SessionState.from_dict(raw)
        self.save_session(state)
        return state
