"""Local FastAPI + Server-Sent Events (SSE) API server for Lecter Micro-GPT."""

from __future__ import annotations

import argparse
import asyncio
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import time
from typing import Any, AsyncIterator, Iterator

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
import torch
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


def _classify_tensor_group(name: str) -> str:
    """Map a parameter name to one of the canonical architecture component groups."""
    if name.startswith("tok_emb") or name.startswith("lm_head"):
        return "Embeddings"
    if ".attn." in name:
        return "Attention"
    if ".ffn." in name:
        return "SwiGLU FFN"
    if "norm" in name:
        return "RMSNorm"
    return "Other"


def _load_optional_json(path: str | Path | None) -> dict[str, Any] | None:
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def _read_training_status(log_dir: Path) -> dict[str, Any]:
    data = _load_optional_json(log_dir / "current_run.json")
    if data is None:
        return {"status": "idle", "message": "No active training run"}
    return data


def _read_jsonl_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    obj = json.loads(stripped)
                    if isinstance(obj, dict):
                        records.append(obj)
                except json.JSONDecodeError:
                    # Skip partial line currently being flushed by trainer
                    continue
    except OSError:
        return []
    return records


def _read_jsonl_from_offset(
    path: Path, offset: int
) -> tuple[list[dict[str, Any]], int]:
    """Read complete JSONL lines starting from byte `offset`, handling file truncation."""
    if not path.exists():
        return [], 0
    try:
        size = path.stat().st_size
        if size < offset:
            offset = 0
        if size == offset:
            return [], offset
        records: list[dict[str, Any]] = []
        with path.open("rb") as f:
            f.seek(offset)
            while True:
                line_start = f.tell()
                raw_line = f.readline()
                if not raw_line:
                    break
                if not raw_line.endswith(b"\n"):
                    # Incomplete line still being written; rewind and wait for next poll
                    f.seek(line_start)
                    break
                stripped = raw_line.decode("utf-8", errors="replace").strip()
                if not stripped:
                    continue
                try:
                    obj = json.loads(stripped)
                    if isinstance(obj, dict):
                        records.append(obj)
                except json.JSONDecodeError:
                    continue
            new_offset = f.tell()
        return records, new_offset
    except OSError:
        return [], offset


def build_model_card(
    engine: InferenceEngine,
    eval_report_path: str | Path | None = None,
    dataset_stats_path: str | Path | None = None,
) -> dict[str, Any]:
    """Compute a complete Model Card & Weights inspection payload from `engine`."""
    model = engine.model
    cfg = model.config
    info = engine.info()

    unique_params = model.num_parameters(non_embedding=False)
    tied_params = int(model.tok_emb.weight.numel()) if cfg.tie_embeddings else 0

    component_order = ("Embeddings", "Attention", "SwiGLU FFN", "RMSNorm")
    component_params: dict[str, int] = {c: 0 for c in component_order}
    component_bytes: dict[str, int] = {c: 0 for c in component_order}
    tensors: list[dict[str, Any]] = []
    total_bytes = 0

    with torch.no_grad():
        for name, param in model.named_parameters():
            group = _classify_tensor_group(name)
            n_params = int(param.numel())
            n_bytes = int(n_params * param.element_size())
            total_bytes += n_bytes

            component_params[group] = component_params.get(group, 0) + n_params
            component_bytes[group] = component_bytes.get(group, 0) + n_bytes

            t_f32 = param.detach().to(device="cpu", dtype=torch.float32)
            mean_val = float(t_f32.mean().item())
            std_val = float(t_f32.std(unbiased=False).item()) if n_params > 1 else 0.0
            min_val = float(t_f32.min().item())
            max_val = float(t_f32.max().item())
            l2_val = float(torch.linalg.vector_norm(t_f32).item())

            pct_total = (100.0 * n_params / unique_params) if unique_params > 0 else 0.0
            tensors.append(
                {
                    "name": name,
                    "group": group,
                    "shape": list(param.shape),
                    "dtype": str(param.dtype).replace("torch.", ""),
                    "num_params": n_params,
                    "pct_total": round(pct_total, 4),
                    "size_kb": round(n_bytes / 1024.0, 2),
                    "mean": round(mean_val, 6),
                    "std": round(std_val, 6),
                    "min": round(min_val, 6),
                    "max": round(max_val, 6),
                    "l2_norm": round(l2_val, 4),
                }
            )

    by_component: list[dict[str, Any]] = []
    for comp in list(component_order) + [
        k for k in component_params if k not in component_order
    ]:
        c_params = component_params.get(comp, 0)
        if c_params == 0 and comp not in component_order:
            continue
        c_bytes = component_bytes.get(comp, 0)
        by_component.append(
            {
                "component": comp,
                "params": c_params,
                "pct_total": round(
                    (100.0 * c_params / unique_params) if unique_params > 0 else 0.0, 2
                ),
                "memory_mb": round(c_bytes / (1024.0 * 1024.0), 4),
            }
        )

    ckpt_size_mb: float | None = None
    if engine.checkpoint_path:
        ckpt_file = Path(engine.checkpoint_path)
        if ckpt_file.exists():
            ckpt_size_mb = round(ckpt_file.stat().st_size / (1024.0 * 1024.0), 2)

    raw_eval = _load_optional_json(eval_report_path)
    evaluation: dict[str, Any] | None = None
    if raw_eval is not None:
        evaluation = {
            "run_id": raw_eval.get("run_id"),
            "checkpoint": raw_eval.get("checkpoint"),
            "stage": raw_eval.get("stage"),
            "step": raw_eval.get("step"),
            "model_params": raw_eval.get("model_params"),
            "metrics": raw_eval.get("metrics", {}),
            "samples_by_persona": raw_eval.get("samples_by_persona", {}),
        }

    dataset = _load_optional_json(dataset_stats_path)

    return {
        "model_name": "LecterMicroGPT (King Lecter of Asguard)",
        "architecture": {
            "n_layers": cfg.n_layers,
            "n_heads": cfg.n_heads,
            "n_kv_heads": cfg.n_kv_heads,
            "head_dim": cfg.head_dim,
            "d_model": cfg.d_model,
            "d_ff": cfg.d_ff,
            "vocab_size": cfg.vocab_size,
            "max_seq_len": cfg.max_seq_len,
            "dropout": cfg.dropout,
            "rope_theta": cfg.rope_theta,
            "rms_norm_eps": cfg.rms_norm_eps,
            "norm_type": "RMSNorm",
            "pos_encoding": "RoPE",
            "ffn_type": "SwiGLU",
            "weight_tying": bool(cfg.tie_embeddings),
        },
        "checkpoint": {
            "path": engine.checkpoint_path,
            "stage": info.get("stage", "unknown"),
            "step": info.get("step", 0),
            "tokens_seen": info.get("tokens_seen", 0),
            "best_val_loss": info.get("best_val_loss"),
            "tokenizer_sha256": info.get("tokenizer_sha256", ""),
            "file_size_mb": ckpt_size_mb,
            "device": info.get("device", "cpu"),
        },
        "parameter_summary": {
            "total_params": unique_params,
            "unique_params": unique_params,
            "tied_params": tied_params,
            "total_memory_mb": round(total_bytes / (1024.0 * 1024.0), 4),
            "by_component": by_component,
        },
        "tensors": tensors,
        "evaluation": evaluation,
        "dataset": dataset,
    }


def create_app(
    engine: InferenceEngine | None = None,
    store: SessionStore | None = None,
    checkpoint_path: str | None = None,
    tokenizer_path: str | None = None,
    db_path: str | None = None,
    device: str | None = None,
    eval_report_path: str | None = None,
    dataset_stats_path: str | None = None,
    training_log_dir: str | Path | None = None,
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
    eval_path = eval_report_path or os.getenv(
        "LECTER_EVAL_REPORT", "eval_reports/eval_sft_tiny_best.json"
    )
    stats_path = dataset_stats_path or os.getenv(
        "LECTER_DATASET_STATS", "data/tokenized/dataset_stats.json"
    )
    train_log_path = Path(
        training_log_dir
        or os.getenv("LECTER_TRAINING_LOG_DIR", "logs/training")
    )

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
        if getattr(app.state, "model_card_cache", None) is None:
            app.state.model_card_cache = build_model_card(
                app.state.engine,
                eval_report_path=eval_path,
                dataset_stats_path=stats_path,
            )
        yield

    app = FastAPI(
        title="Lecter Micro-GPT Chat API",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.engine = engine
    app.state.store = store
    app.state.model_card_cache = None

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

    @app.get("/model-card")
    def model_card(request: Request) -> dict[str, Any]:
        cached = getattr(request.app.state, "model_card_cache", None)
        if cached is None:
            cached = build_model_card(
                _get_engine(request),
                eval_report_path=eval_path,
                dataset_stats_path=stats_path,
            )
            request.app.state.model_card_cache = cached
        return cached

    # ------------------------------------------------------------------
    # Frontier-Lab Live Training Telemetry Endpoints
    # ------------------------------------------------------------------

    @app.get("/training/status")
    def training_status() -> dict[str, Any]:
        return _read_training_status(train_log_path)

    @app.get("/training/metrics")
    def training_metrics(
        since_step: int = 0, limit: int = 5000
    ) -> dict[str, Any]:
        all_records = _read_jsonl_records(train_log_path / "metrics.jsonl")
        filtered = [
            rec for rec in all_records if int(rec.get("step", 0)) > since_step
        ]
        if limit > 0 and len(filtered) > limit:
            filtered = filtered[-limit:]
        return {"metrics": filtered, "count": len(filtered)}

    @app.get("/training/samples")
    def training_samples(limit: int = 200) -> dict[str, Any]:
        samples = _read_jsonl_records(train_log_path / "samples.jsonl")
        if limit > 0 and len(samples) > limit:
            samples = samples[-limit:]
        return {"samples": samples}

    @app.get("/training/stream")
    async def training_stream(
        request: Request,
        since_step: int = 0,
        poll_interval: float = 1.0,
        once: bool = False,
        max_polls: int | None = None,
    ):
        """Stream live training status, metrics, and sample probes over SSE."""
        metrics_file = train_log_path / "metrics.jsonl"
        samples_file = train_log_path / "samples.jsonl"
        poll_sec = max(0.05, min(poll_interval, 10.0))

        async def event_generator() -> AsyncIterator[str]:
            last_status_raw = ""
            metrics_offset = 0
            samples_offset = 0
            last_emit_ts = time.monotonic()

            # Initial snapshot: status, recent metrics, recent samples
            status_obj = _read_training_status(train_log_path)
            last_status_raw = json.dumps(status_obj, sort_keys=True)
            yield _format_sse("status", status_obj)

            init_metrics, metrics_offset = _read_jsonl_from_offset(metrics_file, 0)
            for rec in init_metrics:
                if int(rec.get("step", 0)) > since_step:
                    yield _format_sse("metric", rec)

            init_samples, samples_offset = _read_jsonl_from_offset(samples_file, 0)
            for rec in init_samples:
                yield _format_sse("sample", rec)

            last_emit_ts = time.monotonic()
            if once:
                return

            polls = 0
            while True:
                if await request.is_disconnected():
                    break
                if max_polls is not None and polls >= max_polls:
                    break

                await asyncio.sleep(poll_sec)
                polls += 1
                emitted = False

                cur_status = _read_training_status(train_log_path)
                cur_status_raw = json.dumps(cur_status, sort_keys=True)
                if cur_status_raw != last_status_raw:
                    last_status_raw = cur_status_raw
                    yield _format_sse("status", cur_status)
                    emitted = True

                new_metrics, metrics_offset = _read_jsonl_from_offset(
                    metrics_file, metrics_offset
                )
                for rec in new_metrics:
                    if int(rec.get("step", 0)) > since_step:
                        yield _format_sse("metric", rec)
                        emitted = True

                new_samples, samples_offset = _read_jsonl_from_offset(
                    samples_file, samples_offset
                )
                for rec in new_samples:
                    yield _format_sse("sample", rec)
                    emitted = True

                now = time.monotonic()
                if emitted:
                    last_emit_ts = now
                elif now - last_emit_ts >= 15.0:
                    yield ": keepalive\n\n"
                    last_emit_ts = now

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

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
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                },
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
