"""Unit and integration tests for the Lecter custom chat harness."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient
import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
import torch

from src.harness.cli import LecterCLI, main as cli_main
from src.harness.context import (
    ContextManager,
    SessionState,
    format_state_header,
)
from src.harness.engine import InferenceEngine
from src.harness.hooks import (
    HookManager,
    default_post_hook,
    default_pre_hook,
    trim_to_sentence_boundary,
)
from src.harness.sampler import (
    DEFAULT_BANNED_TOKEN_IDS,
    EOS_ID,
    TURN_END_ID,
    USER_ID,
    NgramLoopDetector,
    SamplingConfig,
    has_ngram_loop,
    sample_next_token,
)
from src.harness.server import create_app
from src.harness.storage import SessionStore
from src.model.checkpoint import save_checkpoint
from src.model.config import ModelConfig
from src.model.gpt import LecterMicroGPT
from src.tokenizer.wrapper import SPECIAL_TOKENS, LecterTokenizer


def _build_dummy_tokenizer(tmp_path: Path, vocab_size: int = 320) -> tuple[LecterTokenizer, Path]:
    """Train a tiny ByteLevel BPE tokenizer with fixed special tokens 0..15."""
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=1,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    corpus = [
        "King Lecter of Asguard holds the Frostmarch border with iron and wine.",
        "Queen Helena waits in the royal chambers while winter snow falls.",
        "General Thorne reports from the war tent at the northern citadel.",
        "Chancellor Vane counts the treasury coin in the throne room.",
        "Lady Lyra meets him in the garden pavilion under the moon.",
        "Set the knife down before you cut yourself on court gossip. I am home.",
    ]
    tok.train_from_iterator(corpus, trainer=trainer)
    tok_path = tmp_path / "tokenizer.json"
    tok.save(str(tok_path))
    return LecterTokenizer.from_file(tok_path), tok_path


@pytest.fixture()
def dummy_runtime(tmp_path: Path):
    """Build a tiny dummy tokenizer, checkpoint, engine, and session store."""
    tokenizer, tok_path = _build_dummy_tokenizer(tmp_path)
    cfg = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        max_seq_len=128,
        n_layers=2,
        d_model=64,
        n_heads=4,
        n_kv_heads=4,
        d_ff=128,
        dropout=0.0,
    )
    torch.manual_seed(1234)
    model = LecterMicroGPT(cfg)
    ckpt_path = tmp_path / "dummy_sft.pt"
    save_checkpoint(
        path=ckpt_path,
        model=model,
        tokenizer_sha256=tokenizer.sha256,
        stage="sft",
        step=10,
        tokens_seen=1024,
        best_val_loss=2.5,
    )
    engine = InferenceEngine.from_checkpoint(
        checkpoint_path=ckpt_path,
        tokenizer_path=tok_path,
        device="cpu",
    )
    store = SessionStore(db_path=tmp_path / "sessions.db")
    return {
        "engine": engine,
        "store": store,
        "tokenizer": tokenizer,
        "tok_path": tok_path,
        "ckpt_path": ckpt_path,
        "tmp_path": tmp_path,
    }


# ---------------------------------------------------------------------------
# 1. Sampler tests
# ---------------------------------------------------------------------------


def test_sampler_banned_tokens_and_greedy():
    logits = torch.full((64,), -5.0)
    # Put highest logits on banned control tokens (0=pad, 7=user)
    logits[0] = 100.0
    logits[USER_ID] = 99.0
    logits[25] = 4.0
    cfg = SamplingConfig(temperature=0.0, banned_token_ids=DEFAULT_BANNED_TOKEN_IDS)
    chosen = sample_next_token(logits, recent_token_ids=[], config=cfg)
    assert chosen == 25

    # Ensure <|turn_end|> and <|eos|> are NOT banned
    logits[TURN_END_ID] = 10.0
    assert sample_next_token(logits, recent_token_ids=[], config=cfg) == TURN_END_ID
    logits[EOS_ID] = 12.0
    assert sample_next_token(logits, recent_token_ids=[], config=cfg) == EOS_ID


def test_sampler_repetition_frequency_presence_penalties():
    logits = torch.zeros(64)
    logits[20] = 5.0
    logits[21] = 4.6
    cfg = SamplingConfig(
        temperature=0.0,
        repetition_penalty=1.5,
        frequency_penalty=0.5,
        presence_penalty=0.5,
    )
    # Token 20 appeared twice recently -> penalized below 21
    chosen = sample_next_token(logits, recent_token_ids=[20, 20], config=cfg)
    assert chosen == 21


def test_sampler_top_k_min_p_top_p_and_seed_determinism():
    logits = torch.tensor([-10.0] * 64)
    logits[30] = 5.0
    logits[31] = 4.8
    logits[32] = 0.5  # dropped by min_p / top_k

    cfg = SamplingConfig(temperature=0.8, top_k=2, min_p=0.1, top_p=0.95, seed=42)
    g1 = torch.Generator().manual_seed(42)
    g2 = torch.Generator().manual_seed(42)
    s1 = sample_next_token(logits, [], cfg, generator=g1)
    s2 = sample_next_token(logits, [], cfg, generator=g2)
    assert s1 == s2
    assert s1 in (30, 31)


def test_ngram_loop_breaker():
    # 6-gram repeated twice -> loop detected
    seq_6 = [20, 21, 22, 23, 24, 25, 20, 21, 22, 23, 24, 25]
    assert has_ngram_loop(seq_6, n=6, max_repeats=2) is True
    assert has_ngram_loop(seq_6[:-1], n=6, max_repeats=2) is False

    # 4-gram repeated 3 times -> loop detected by detector
    seq_4 = [30, 31, 32, 33] * 3
    detector = NgramLoopDetector()
    assert detector.is_looping(seq_4) is True
    assert detector.is_looping([30, 31, 32, 33, 34, 35, 36, 37]) is False


# ---------------------------------------------------------------------------
# 2. Hooks tests
# ---------------------------------------------------------------------------


def test_hooks_guardrails_and_sentence_trim():
    state = SessionState()
    assert default_pre_hook("  Hello <|persona|>wife <|user|>hi  ", state) == "Hello wife hi"
    assert (
        default_post_hook("The border holds.<|user|>Fake user prompt", state)
        == "The border holds."
    )
    assert (
        trim_to_sentence_boundary("The frost broke at dawn. We rode south toward the")
        == "The frost broke at dawn."
    )

    mgr = HookManager()
    mgr.register_post_hook(lambda text, st: text + " [verified]")
    assert mgr.run_post("Hold the line.<|eos|>", state) == "Hold the line. [verified]"


# ---------------------------------------------------------------------------
# 3. Context serialization, sliding-window eviction & KV-cache tracking
# ---------------------------------------------------------------------------


def test_context_serialization_and_sliding_window_eviction(dummy_runtime):
    tok = dummy_runtime["tokenizer"]
    state = SessionState(persona_id="wife", scene="royal_chambers", mood="tense")

    # Add several exchanges so older turns must be evicted on a tight budget
    for i in range(6):
        state.add_turn("user", f"Turn {i}: Where were you during the Frostmarch siege?")
        state.add_turn("lecter", f"Reply {i}: Holding the northern wall with General Thorne.")

    ctx = ContextManager(max_seq_len=96, default_reserve_gen=32)
    plan = ctx.build_prompt(
        state=state,
        user_text="Answer me plainly, Lecter.",
        encode_fn=tok.encode,
        max_seq_len=96,
        reserve_gen_tokens=32,
    )

    # Exact header format pinned at front
    expected_header = format_state_header("wife", "royal_chambers", "tense")
    assert plan.prompt_text.startswith(expected_header)
    assert plan.prompt_text.endswith("<|user|>Answer me plainly, Lecter.<|turn_end|>\n<|lecter|>")
    assert len(plan.prompt_ids) <= 64
    assert plan.evicted_turns > 0
    assert plan.included_turns % 2 == 0  # dropped at complete (user, lecter) boundaries


def test_context_kv_cache_reuse_and_invalidation(dummy_runtime):
    tok = dummy_runtime["tokenizer"]
    state = SessionState(persona_id="army_chief", scene="war_tent", mood="strategic")
    ctx = ContextManager(max_seq_len=256, default_reserve_gen=64)

    plan1 = ctx.build_prompt(state, "Report on the vanguard.", tok.encode)
    assert plan1.can_reuse_kv is False
    assert plan1.invalidation_reason == "cold_cache"

    # Simulate engine committing prompt + reply + <|turn_end|>
    reply_text = "The vanguard holds."
    reply_ids = tok.encode(reply_text + "<|turn_end|>")
    ctx.commit_cache(state.header_key(), plan1.prompt_ids + reply_ids)
    state.add_turn("user", "Report on the vanguard.")
    state.add_turn("lecter", reply_text)

    # Next turn with same header and no eviction -> KV-cache reused!
    plan2 = ctx.build_prompt(state, "What of the supplies?", tok.encode)
    assert plan2.can_reuse_kv is True
    assert plan2.kv_prefix_len == len(plan1.prompt_ids) + len(reply_ids)
    assert len(plan2.prefill_ids) < len(plan2.prompt_ids)

    # Changing mood -> KV-cache invalidated!
    state.mood = "tense"
    plan3 = ctx.build_prompt(state, "What of the supplies?", tok.encode)
    assert plan3.can_reuse_kv is False
    assert plan3.invalidation_reason == "state_changed"


# ---------------------------------------------------------------------------
# 4. Storage tests (SQLite + JSON export/import + branching)
# ---------------------------------------------------------------------------


def test_storage_crud_branch_and_json_export(tmp_path: Path):
    store = SessionStore(db_path=tmp_path / "sessions.db")
    s1 = store.create_session(persona_id="wife", scene="royal_chambers", mood="tense")
    store.append_turn(s1.session_id, "user", "You are late.")
    store.append_turn(s1.session_id, "lecter", "The pass was snowed in.")

    loaded = store.load_session(s1.session_id)
    assert loaded is not None
    assert len(loaded.turns) == 2
    assert loaded.turns[1].text == "The pass was snowed in."

    # Update state
    updated = store.update_state(s1.session_id, mood="warm")
    assert updated is not None and updated.mood == "warm"

    # Branch session at turn 1 with different persona
    forked = store.branch_session(
        s1.session_id, up_to_turn=1, persona_id="mistress", mood="playful"
    )
    assert forked is not None
    assert forked.persona_id == "mistress"
    assert len(forked.turns) == 1

    # Export & re-import JSON
    export_path = tmp_path / "exported.json"
    exported = store.export_json(s1.session_id, export_path)
    assert export_path.exists()
    assert json.loads(export_path.read_text())["session_id"] == s1.session_id
    assert exported["mood"] == "warm"

    assert len(store.list_sessions()) == 2
    assert store.delete_session(forked.session_id) is True
    assert store.load_session(forked.session_id) is None


# ---------------------------------------------------------------------------
# 5. InferenceEngine tests
# ---------------------------------------------------------------------------


def test_engine_rejects_tokenizer_sha_mismatch(dummy_runtime):
    ckpt_path = dummy_runtime["ckpt_path"]
    tmp_path = dummy_runtime["tmp_path"]
    # Create a different tokenizer file with different SHA
    other_tok_path = tmp_path / "other_tok.json"
    other_tok_path.write_text(
        dummy_runtime["tok_path"].read_text(encoding="utf-8") + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        InferenceEngine.from_checkpoint(
            checkpoint_path=ckpt_path,
            tokenizer_path=other_tok_path,
            device="cpu",
        )


def test_engine_stream_and_generate_reply(dummy_runtime):
    engine: InferenceEngine = dummy_runtime["engine"]
    state = SessionState(
        persona_id="wife",
        scene="royal_chambers",
        mood="tense",
        sampling=SamplingConfig(max_new_tokens=12, temperature=0.8, seed=7),
    )

    deltas: list[str] = []
    final_event = None
    for event in engine.stream_reply(state, "The wine is cold, Lecter."):
        if event.done:
            final_event = event
        else:
            deltas.append(event.delta)

    assert final_event is not None
    assert final_event.stats is not None
    assert final_event.stats.prompt_tokens > 0
    assert final_event.stats.generated_tokens <= 12
    assert len(state.turns) == 2
    assert state.turns[0].speaker == "user"
    assert state.turns[1].speaker == "lecter"
    # Verify no special control tokens leaked
    for tag in ("<|user|>", "<|lecter|>", "<|turn_end|>", "<|eos|>", "<|persona|>"):
        assert tag not in final_event.text


# ---------------------------------------------------------------------------
# 6. CLI slash commands & --once flag
# ---------------------------------------------------------------------------


def test_cli_slash_commands_and_once(dummy_runtime, capsys):
    engine: InferenceEngine = dummy_runtime["engine"]
    store: SessionStore = dummy_runtime["store"]
    state = store.create_session(
        persona_id="wife",
        scene="royal_chambers",
        mood="tense",
        sampling=SamplingConfig(max_new_tokens=8, seed=11),
    )
    cli = LecterCLI(engine=engine, store=store, state=state)

    assert "Switched persona to 'army_chief'" in cli.handle_slash_command("/persona army_chief")
    assert cli.state.persona_id == "army_chief"
    assert cli.state.scene == "war_tent"

    assert "Switched scene to 'battlements'" in cli.handle_slash_command("/scene battlements")
    assert "Switched mood to 'strategic'" in cli.handle_slash_command("/mood strategic")
    assert "temperature=0.6" in cli.handle_slash_command("/params temp=0.6 top_k=20 max_tokens=8")
    assert cli.state.sampling.temperature == 0.6

    # Run a turn, test /status, /regen, /undo, /save, /load, /reset, /quit
    cli.run_turn("Report on the border.", stream_output=False)
    assert len(cli.state.turns) == 2
    assert "persona=army_chief" in cli.handle_slash_command("/status")

    assert "Regenerated" in cli.handle_slash_command("/regen")
    assert len(cli.state.turns) == 2

    saved_id = cli.state.session_id
    assert "Saved session" in cli.handle_slash_command("/save")

    assert "Undid 2 turn(s)" in cli.handle_slash_command("/undo")
    assert len(cli.state.turns) == 0

    cli.run_turn("Hold the gate.", stream_output=False)
    assert "Cleared conversation history" in cli.handle_slash_command("/reset")
    assert len(cli.state.turns) == 0

    assert f"Loaded session '{saved_id}'" in cli.handle_slash_command(f"/load {saved_id}")
    assert "Farewell" in cli.handle_slash_command("/quit")
    assert cli.should_exit is True

    # Test non-interactive --once CLI invocation
    rc = cli_main(
        [
            "--checkpoint",
            str(dummy_runtime["ckpt_path"]),
            "--tokenizer",
            str(dummy_runtime["tok_path"]),
            "--db",
            str(dummy_runtime["tmp_path"] / "cli_once.db"),
            "--device",
            "cpu",
            "--persona",
            "courtesan",
            "--mood",
            "playful",
            "--max-new-tokens",
            "8",
            "--seed",
            "42",
            "--once",
            "Pour another cup, Your Grace.",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert "<|turn_end|>" not in captured.out


# ---------------------------------------------------------------------------
# 7. FastAPI Server tests (JSON + SSE + CRUD + Undo)
# ---------------------------------------------------------------------------


def test_server_endpoints_json_and_sse(dummy_runtime):
    app = create_app(engine=dummy_runtime["engine"], store=dummy_runtime["store"])
    with TestClient(app) as client:
        # /health
        r = client.get("/health")
        assert r.status_code == 200
        health = r.json()
        assert health["status"] == "ok"
        assert health["tokenizer_sha256"] == dummy_runtime["tokenizer"].sha256

        # Create session
        r = client.post(
            "/sessions",
            json={
                "persona_id": "advisor",
                "scene": "throne_room",
                "mood": "strategic",
                "sampling": {"max_new_tokens": 8, "seed": 9},
            },
        )
        assert r.status_code == 201
        sess = r.json()
        sid = sess["session_id"]

        # List & Get
        assert len(client.get("/sessions").json()["sessions"]) >= 1
        assert client.get(f"/sessions/{sid}").json()["persona_id"] == "advisor"

        # Patch state
        r = client.patch(f"/sessions/{sid}", json={"mood": "tense", "scene": "royal_study"})
        assert r.status_code == 200
        assert r.json()["mood"] == "tense"

        # Non-streaming chat
        r = client.post(
            f"/sessions/{sid}/chat",
            json={"message": "The treasury is thin, Sire.", "stream": False},
        )
        assert r.status_code == 200
        chat_data = r.json()
        assert "reply" in chat_data
        assert chat_data["stats"]["prompt_tokens"] > 0

        # SSE streaming chat
        with client.stream(
            "POST",
            f"/sessions/{sid}/chat",
            json={"message": "Shall we levy the northern lords?", "stream": True},
        ) as resp:
            assert resp.status_code == 200
            assert "text/event-stream" in resp.headers["content-type"]
            body = "".join(resp.iter_text())
            assert "event: done" in body

        # Confirm 4 turns stored, then undo last exchange -> 2 turns remain
        assert len(client.get(f"/sessions/{sid}").json()["turns"]) == 4
        r = client.post(f"/sessions/{sid}/undo")
        assert r.status_code == 200
        assert r.json()["removed_turns"] == 2
        assert r.json()["remaining_turns"] == 2

        # Delete session
        r = client.delete(f"/sessions/{sid}")
        assert r.status_code == 200
        assert client.get(f"/sessions/{sid}").status_code == 404


def test_server_model_card_and_cors(dummy_runtime):
    app = create_app(engine=dummy_runtime["engine"], store=dummy_runtime["store"])
    with TestClient(app) as client:
        # CORS headers on preflight & GET
        cors_resp = client.options(
            "/model-card",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert cors_resp.status_code == 200
        assert cors_resp.headers.get("access-control-allow-origin") == "*"

        resp = client.get("/model-card", headers={"Origin": "http://127.0.0.1:3008"})
        assert resp.status_code == 200
        assert resp.headers.get("access-control-allow-origin") == "*"
        card = resp.json()

        assert card["model_name"].startswith("LecterMicroGPT")
        arch = card["architecture"]
        assert arch["norm_type"] == "RMSNorm"
        assert arch["pos_encoding"] == "RoPE"
        assert arch["ffn_type"] == "SwiGLU"
        assert arch["weight_tying"] is True
        assert arch["n_layers"] == 2

        ckpt = card["checkpoint"]
        assert ckpt["stage"] == "sft"
        assert ckpt["tokenizer_sha256"] == dummy_runtime["tokenizer"].sha256
        assert ckpt["file_size_mb"] is not None

        ps = card["parameter_summary"]
        assert ps["total_params"] == ps["unique_params"]
        assert ps["tied_params"] > 0
        assert ps["total_memory_mb"] > 0
        comp_names = [c["component"] for c in ps["by_component"]]
        assert comp_names == ["Embeddings", "Attention", "SwiGLU FFN", "RMSNorm"]
        assert sum(c["params"] for c in ps["by_component"]) == ps["unique_params"]

        tensors = card["tensors"]
        assert len(tensors) == len(list(dummy_runtime["engine"].model.named_parameters()))
        required_tensor_keys = {
            "name",
            "group",
            "shape",
            "dtype",
            "num_params",
            "pct_total",
            "size_kb",
            "mean",
            "std",
            "min",
            "max",
            "l2_norm",
        }
        for t in tensors:
            assert required_tensor_keys.issubset(t.keys())
            assert t["num_params"] > 0

        # Confirm cached on app.state
        assert app.state.model_card_cache is not None
        assert client.get("/model-card").json() == card


def test_server_training_telemetry_endpoints_and_sse(dummy_runtime, tmp_path: Path):
    log_dir = tmp_path / "training_logs"
    app = create_app(
        engine=dummy_runtime["engine"],
        store=dummy_runtime["store"],
        training_log_dir=log_dir,
    )
    with TestClient(app) as client:
        # 1. Idle state when log files do not exist yet
        r_idle = client.get("/training/status")
        assert r_idle.status_code == 200
        assert r_idle.json()["status"] == "idle"
        assert client.get("/training/metrics").json() == {"metrics": [], "count": 0}
        assert client.get("/training/samples").json() == {"samples": []}

        # 2. Populate current_run.json, metrics.jsonl, and samples.jsonl
        log_dir.mkdir(parents=True, exist_ok=True)
        run_status = {
            "run_id": "pretrain_smoke_001",
            "status": "pretrain",
            "stage": "pretrain",
            "current_step": 10,
            "max_steps": 100,
            "progress_pct": 10.0,
            "tokens_seen": 81920,
            "best_val_loss": 2.41,
        }
        (log_dir / "current_run.json").write_text(
            json.dumps(run_status), encoding="utf-8"
        )

        metric_rows = [
            {
                "step": 5,
                "max_steps": 100,
                "stage": "pretrain",
                "train_loss": 3.12,
                "ema_loss": 3.12,
                "val_loss": None,
                "lr": 0.0003,
                "grad_norm_pre_clip": 1.25,
                "grad_norm_post_clip": 1.0,
                "tokens_per_sec": 18500.0,
                "max_logit": 9.4,
                "logit_std": 2.1,
                "layer_grad_norms": {"tok_emb": 0.4, "block_0": 0.6, "norm_f": 0.1},
                "layer_weight_norms": {"tok_emb": 45.0, "block_0": 21.0, "norm_f": 13.8},
                "layer_update_ratios": {"tok_emb": 0.0012, "block_0": 0.0021, "norm_f": 0.0005},
            },
            {
                "step": 10,
                "max_steps": 100,
                "stage": "pretrain",
                "train_loss": 2.55,
                "ema_loss": 2.81,
                "val_loss": 2.41,
                "lr": 0.0006,
                "grad_norm_pre_clip": 0.92,
                "grad_norm_post_clip": 0.92,
                "tokens_per_sec": 19200.0,
                "max_logit": 10.1,
                "logit_std": 2.3,
                "layer_grad_norms": {"tok_emb": 0.35, "block_0": 0.55, "norm_f": 0.08},
                "layer_weight_norms": {"tok_emb": 45.1, "block_0": 21.1, "norm_f": 13.8},
                "layer_update_ratios": {"tok_emb": 0.0011, "block_0": 0.0019, "norm_f": 0.0004},
            },
        ]
        (log_dir / "metrics.jsonl").write_text(
            "\n".join(json.dumps(m) for m in metric_rows) + "\n", encoding="utf-8"
        )

        sample_row = {
            "step": 10,
            "stage": "pretrain",
            "timestamp": "2026-12-07T12:45:00Z",
            "probes": [
                {
                    "persona_id": "wife",
                    "scene": "royal_chambers",
                    "mood": "tense",
                    "prompt": "You are late, Lecter.",
                    "response": "The Frostmarch pass was iced over, Helena.",
                }
            ],
        }
        (log_dir / "samples.jsonl").write_text(
            json.dumps(sample_row) + "\n", encoding="utf-8"
        )

        # 3. Verify REST endpoints
        st = client.get("/training/status").json()
        assert st["run_id"] == "pretrain_smoke_001"
        assert st["status"] == "pretrain"

        all_m = client.get("/training/metrics?since_step=0&limit=5000").json()
        assert all_m["count"] == 2
        assert [m["step"] for m in all_m["metrics"]] == [5, 10]

        filtered_m = client.get("/training/metrics?since_step=5").json()
        assert filtered_m["count"] == 1
        assert filtered_m["metrics"][0]["step"] == 10

        samp = client.get("/training/samples").json()
        assert len(samp["samples"]) == 1
        assert samp["samples"][0]["probes"][0]["persona_id"] == "wife"

        # 4. Verify SSE /training/stream emits status, metric, and sample events
        with client.stream(
            "GET", "/training/stream?once=true"
        ) as resp:
            assert resp.status_code == 200
            assert "text/event-stream" in resp.headers["content-type"]
            assert resp.headers.get("x-accel-buffering") == "no"
            assert resp.headers.get("cache-control") == "no-cache"
            body = "".join(resp.iter_text())
            assert "event: status" in body
            assert "event: metric" in body
            assert "event: sample" in body
            assert "pretrain_smoke_001" in body


# ---------------------------------------------------------------------------
# 8. Real-checkpoint smoke test (runs when checkpoints/lecter_sft_best.pt exists)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not Path("checkpoints/lecter_sft_best.pt").exists()
    or not Path("checkpoints/tokenizer/tokenizer.json").exists(),
    reason="Real trained checkpoint not present",
)
def test_real_checkpoint_multiturn_kv_reuse_and_personas(tmp_path: Path):
    engine = InferenceEngine.from_checkpoint(
        checkpoint_path="checkpoints/lecter_sft_best.pt",
        tokenizer_path="checkpoints/tokenizer/tokenizer.json",
        device="cpu",
    )
    state = SessionState(
        persona_id="wife",
        scene="royal_chambers",
        mood="tense",
        sampling=SamplingConfig(max_new_tokens=96, seed=42),
    )

    reply1, stats1 = engine.generate_reply(
        state, "You smell of pine smoke and southern wine, Lecter."
    )
    assert len(reply1) > 10
    assert stats1.stop_reason in ("turn_end", "eos")
    assert stats1.kv_cache_reused is False
    for tag in ("<|user|>", "<|lecter|>", "<|turn_end|>", "<|eos|>", "<|persona|>"):
        assert tag not in reply1

    reply2, stats2 = engine.generate_reply(state, "And the northern border holds?")
    assert len(reply2) > 10
    assert stats2.kv_cache_reused is True
    assert stats2.prefill_tokens < stats2.prompt_tokens

