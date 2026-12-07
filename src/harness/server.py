"""Local FastAPI + Server-Sent Events (SSE) API server for Lecter Micro-GPT."""

from __future__ import annotations

import argparse
from contextlib import asynccontextmanager
import json
import os
from typing import Any, Iterator

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
import uvicorn

from src.harness.context import DEFAULT_SCENES, VALID_MOODS, VALID_PERSONAS
from src.harness.engine import InferenceEngine
from src.harness.sampler import SamplingConfig
from src.harness.storage import SessionStore


class SamplingParamsModel(BaseModel):
    temperature: float | None = Field(default=None, ge=0.0, le=5.0)
    top_k: int | None = Field(default=None, ge=0)
    min_p: float | None = Field(default=None, ge=0.0, le=1.0)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    repetition_penalty: float | None = Field(default=None, ge=0.5, le=5.0)
    frequency_penalty: float | None = Field(default=None, ge=-2.0, le=5.0)
    presence_penalty: float | None = Field(default=None, ge=-2.0, le=5.0)
    max_new_tokens: int | None = Field(default=None, ge=1, le=1024)
    seed: int | None = None


class CreateSessionRequest(BaseModel):
    persona_id: str = "wife"
    scene: str | None = None
    mood: str = "tense"
    session_id: str | None = None
    sampling: SamplingParamsModel | None = None


class UpdateSessionRequest(BaseModel):
    persona_id: str | None = None
    scene: str | None = None
    mood: str | None = None
    sampling: SamplingParamsModel | None = None


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    stream: bool = False
    sampling: SamplingParamsModel | None = None


def _merge_sampling(
    base: SamplingConfig, override: SamplingParamsModel | None
) -> SamplingConfig:
    if override is None:
        return base
    merged = base.to_dict()
    for key, val in override.model_dump(exclude_none=True).items():
        merged[key] = val
    return SamplingConfig.from_dict(merged)


def _format_sse(event_name: str, payload: dict[str, Any]) -> str:
    return f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def create_app(
    engine: InferenceEngine | None = None,
    store: SessionStore | None = None,
    checkpoint_path: str | None = None,
    tokenizer_path: str | None = None,
    db_path: str | None = None,
    device: str | None = None,
) -> FastAPI:
    """Create and configure the Lecter FastAPI application."""
    ckpt = checkpoint_path or os.getenv(
        "LECTER_CHECKPOINT", "checkpoints/lecter_sft_best.pt"
    )
    tok = tokenizer_path or os.getenv(
        "LECTER_TOKENIZER", "checkpoints/tokenizer/tokenizer.json"
    )
    db = db_path or os.getenv("LECTER_DB_PATH", "data/sessions.db")
    dev = device or os.getenv("LECTER_DEVICE", "auto")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if getattr(app.state, "engine", None) is None:
            app.state.engine = InferenceEngine.from_checkpoint(
                checkpoint_path=ckpt,
                tokenizer_path=tok,
                device=dev,
            )
        if getattr(app.state, "store", None) is None:
            app.state.store = SessionStore(db_path=db)
        yield

    app = FastAPI(
        title="Lecter Micro-GPT Chat API",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.engine = engine
    app.state.store = store

    def _get_engine(request: Request) -> InferenceEngine:
        eng = getattr(request.app.state, "engine", None)
        if eng is None:
            raise HTTPException(status_code=503, detail="Inference engine not loaded")
        return eng

    def _get_store(request: Request) -> SessionStore:
        st = getattr(request.app.state, "store", None)
        if st is None:
            st = SessionStore(db_path=db)
            request.app.state.store = st
        return st

    @app.get("/health")
    def health(request: Request) -> dict[str, Any]:
        return _get_engine(request).info()

    @app.get("/sessions")
    def list_sessions(request: Request, limit: int = 50) -> dict[str, Any]:
        return {"sessions": _get_store(request).list_sessions(limit=limit)}

    @app.post("/sessions", status_code=201)
    def create_session(
        body: CreateSessionRequest, request: Request
    ) -> dict[str, Any]:
        if body.persona_id not in VALID_PERSONAS:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid persona_id '{body.persona_id}'. Valid: {list(VALID_PERSONAS)}",
            )
        if body.mood not in VALID_MOODS:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid mood '{body.mood}'. Valid: {list(VALID_MOODS)}",
            )
        sampling = _merge_sampling(SamplingConfig(), body.sampling)
        state = _get_store(request).create_session(
            persona_id=body.persona_id,
            scene=body.scene or DEFAULT_SCENES.get(body.persona_id, "royal_chambers"),
            mood=body.mood,
            session_id=body.session_id,
            sampling=sampling,
        )
        return state.to_dict()

    @app.get("/sessions/{session_id}")
    def get_session(session_id: str, request: Request) -> dict[str, Any]:
        state = _get_store(request).load_session(session_id)
        if state is None:
            raise HTTPException(status_code=404, detail="Session not found")
        return state.to_dict()

    @app.patch("/sessions/{session_id}")
    def update_session(
        session_id: str, body: UpdateSessionRequest, request: Request
    ) -> dict[str, Any]:
        store_inst = _get_store(request)
        state = store_inst.load_session(session_id)
        if state is None:
            raise HTTPException(status_code=404, detail="Session not found")
        if body.persona_id is not None and body.persona_id not in VALID_PERSONAS:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid persona_id '{body.persona_id}'. Valid: {list(VALID_PERSONAS)}",
            )
        if body.mood is not None and body.mood not in VALID_MOODS:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid mood '{body.mood}'. Valid: {list(VALID_MOODS)}",
            )

        state_changed = False
        if body.persona_id is not None and body.persona_id != state.persona_id:
            state.persona_id = body.persona_id
            state_changed = True
        if body.scene is not None and body.scene != state.scene:
            state.scene = body.scene
            state_changed = True
        if body.mood is not None and body.mood != state.mood:
            state.mood = body.mood
            state_changed = True
        if body.sampling is not None:
            state.sampling = _merge_sampling(state.sampling, body.sampling)

        if state_changed:
            _get_engine(request).invalidate_session_cache(session_id)

        store_inst.save_session(state)
        return state.to_dict()

    @app.delete("/sessions/{session_id}")
    def delete_session(session_id: str, request: Request) -> dict[str, Any]:
        deleted = _get_store(request).delete_session(session_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Session not found")
        _get_engine(request).invalidate_session_cache(session_id)
        return {"deleted": True, "session_id": session_id}

    @app.post("/sessions/{session_id}/undo")
    def undo_session(session_id: str, request: Request) -> dict[str, Any]:
        store_inst = _get_store(request)
        state = store_inst.load_session(session_id)
        if state is None:
            raise HTTPException(status_code=404, detail="Session not found")
        removed = state.undo_last_exchange()
        _get_engine(request).invalidate_session_cache(session_id)
        store_inst.save_session(state)
        return {
            "session_id": session_id,
            "removed_turns": len(removed),
            "remaining_turns": len(state.turns),
            "session": state.to_dict(),
        }

    @app.post("/sessions/{session_id}/chat")
    def chat(session_id: str, body: ChatRequest, request: Request):
        store_inst = _get_store(request)
        eng = _get_engine(request)
        state = store_inst.load_session(session_id)
        if state is None:
            raise HTTPException(status_code=404, detail="Session not found")

        sampling = _merge_sampling(state.sampling, body.sampling)

        if body.stream:

            def event_stream() -> Iterator[str]:
                for event in eng.stream_reply(
                    state, body.message, sampling_override=sampling
                ):
                    if not event.done:
                        yield _format_sse("token", {"delta": event.delta})
                    else:
                        store_inst.save_session(state)
                        yield _format_sse(
                            "done",
                            {
                                "session_id": session_id,
                                "text": event.text,
                                "stats": event.stats.to_dict() if event.stats else None,
                            },
                        )

            return StreamingResponse(
                event_stream(),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )

        reply, stats = eng.generate_reply(
            state, body.message, sampling_override=sampling
        )
        store_inst.save_session(state)
        return {
            "session_id": session_id,
            "persona_id": state.persona_id,
            "scene": state.scene,
            "mood": state.mood,
            "reply": reply,
            "stats": stats.to_dict(),
        }

    return app


# Module-level ASGI app for `uvicorn src.harness.server:app`
app = create_app()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="lecter-server",
        description="Local FastAPI + SSE server for King Lecter Micro-GPT",
    )
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--checkpoint", default="checkpoints/lecter_sft_best.pt")
    parser.add_argument("--tokenizer", default="checkpoints/tokenizer/tokenizer.json")
    parser.add_argument("--db", default="data/sessions.db")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)

    app = create_app(
        checkpoint_path=args.checkpoint,
        tokenizer_path=args.tokenizer,
        db_path=args.db,
        device=args.device,
    )
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
