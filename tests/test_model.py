"""Unit and verification tests for LecterMicroGPT, checkpointing, and SFT masking."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from src.model.checkpoint import load_checkpoint, save_checkpoint
from src.model.config import ModelConfig
from src.model.gpt import LecterMicroGPT
from src.training.dataset import (
    BOS_ID,
    EOS_ID,
    LECTER_ID,
    MOOD_ID,
    PAD_ID,
    PERSONA_ID,
    SCENE_ID,
    TURN_END_ID,
    USER_ID,
    build_sft_labels,
)


def _debug_config(**overrides) -> ModelConfig:
    params = dict(
        vocab_size=256,
        max_seq_len=64,
        n_layers=2,
        d_model=64,
        n_heads=4,
        n_kv_heads=4,
        d_ff=128,
        dropout=0.0,
    )
    params.update(overrides)
    return ModelConfig(**params)


def test_tiny_config_and_weight_tying() -> None:
    cfg = ModelConfig.tiny()
    model = LecterMicroGPT(cfg)
    assert model.lm_head.weight is model.tok_emb.weight
    n_params = model.num_parameters()
    # Spec: Tiny ~3.4M parameters
    assert 3_000_000 <= n_params <= 4_000_000, f"Unexpected Tiny param count: {n_params}"

    yaml_path = Path("configs/model_tiny.yaml")
    if yaml_path.exists():
        yaml_cfg = ModelConfig.from_yaml(yaml_path)
        assert yaml_cfg.vocab_size == 4096
        assert yaml_cfg.d_model == 192
        assert yaml_cfg.rms_norm_eps == pytest.approx(1e-6)


def test_causal_mask_invariance() -> None:
    """Modifying token at position t+1 must produce 0.0 change in logits at 0..t."""
    torch.manual_seed(0)
    cfg = _debug_config(dropout=0.0)
    model = LecterMicroGPT(cfg)
    model.eval()

    x1 = torch.randint(0, cfg.vocab_size, (2, 16))
    x2 = x1.clone()
    t = 7
    x2[:, t + 1 :] = (x2[:, t + 1 :] + 17) % cfg.vocab_size

    with torch.no_grad():
        logits1, _ = model(x1)
        logits2, _ = model(x2)

    max_diff = (logits1[:, : t + 1, :] - logits2[:, : t + 1, :]).abs().max().item()
    assert max_diff == pytest.approx(0.0, abs=1e-6), f"Causal leak detected: max_diff={max_diff}"

    # Verify future positions actually changed
    future_diff = (logits1[:, t + 1 :, :] - logits2[:, t + 1 :, :]).abs().max().item()
    assert future_diff > 1e-3


@pytest.mark.parametrize("n_kv_heads", [4, 2])
def test_kv_cache_equivalence(n_kv_heads: int) -> None:
    """Prefill k tokens + decode m tokens with KV-cache must match full forward pass."""
    torch.manual_seed(42)
    cfg = _debug_config(n_heads=4, n_kv_heads=n_kv_heads, dropout=0.0)
    model = LecterMicroGPT(cfg)
    model.eval()

    k, m = 10, 8
    full_ids = torch.randint(0, cfg.vocab_size, (2, k + m))

    with torch.no_grad():
        full_logits, _ = model(full_ids, kv_cache=None, start_pos=0)

        # Prefill k tokens
        prefill_logits, kv_cache = model(full_ids[:, :k], kv_cache=None, start_pos=0)
        assert (prefill_logits - full_logits[:, :k, :]).abs().max().item() < 1e-5

        # Decode m tokens step by step
        step_logits = []
        for i in range(m):
            tok = full_ids[:, k + i : k + i + 1]
            out, kv_cache = model(tok, kv_cache=kv_cache, start_pos=k + i)
            step_logits.append(out)
        decoded_logits = torch.cat(step_logits, dim=1)

        max_diff = (decoded_logits - full_logits[:, k:, :]).abs().max().item()
        assert max_diff < 1e-4, f"KV-cache mismatch: max_diff={max_diff}"

        # Also test multi-token incremental chunked prefill with existing KV-cache
        _, chunk_cache = model(full_ids[:, :k], kv_cache=None, start_pos=0)
        chunk_logits, _ = model(full_ids[:, k:], kv_cache=chunk_cache, start_pos=k)
        chunk_diff = (chunk_logits - full_logits[:, k:, :]).abs().max().item()
        assert chunk_diff < 1e-4, f"Chunked KV-cache mismatch: max_diff={chunk_diff}"


def test_single_batch_overfit_smoke() -> None:
    """Model must reduce CE loss on a fixed 4-sequence batch to < 0.05 within 200 steps."""
    torch.manual_seed(123)
    cfg = _debug_config(vocab_size=128, max_seq_len=32, n_layers=2, d_model=64, d_ff=128, dropout=0.0)
    model = LecterMicroGPT(cfg)
    model.train()

    batch = torch.randint(1, cfg.vocab_size, (4, 25))
    x = batch[:, :-1].contiguous()
    y = batch[:, 1:].contiguous()

    optimizer = model.configure_optimizers(weight_decay=0.01, lr=3e-3)
    final_loss = float("inf")
    for _ in range(200):
        optimizer.zero_grad(set_to_none=True)
        logits, _ = model(x)
        loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        final_loss = float(loss.item())
        if final_loss < 0.05:
            break

    assert final_loss < 0.05, f"Failed to overfit single batch: final_loss={final_loss:.4f}"


def test_checkpoint_round_trip(tmp_path: Path) -> None:
    """Checkpoint save/load must preserve weights, config, metadata, and SHA-256 verification."""
    torch.manual_seed(7)
    cfg = _debug_config(dropout=0.0)
    model = LecterMicroGPT(cfg)
    model.eval()

    ckpt_path = tmp_path / "test_ckpt.pt"
    fake_sha = "abc123def456"
    save_checkpoint(
        ckpt_path,
        model=model,
        tokenizer_sha256=fake_sha,
        stage="sft",
        step=250,
        tokens_seen=123456,
        best_val_loss=1.85,
        metrics={"val_loss": 1.85, "val_ppl": 6.36},
    )

    loaded_model, meta = load_checkpoint(
        ckpt_path,
        device="cpu",
        expected_tokenizer_sha256=fake_sha,
    )
    loaded_model.eval()

    assert meta["tokenizer_sha256"] == fake_sha
    assert meta["stage"] == "sft"
    assert meta["step"] == 250
    assert meta["tokens_seen"] == 123456
    assert meta["best_val_loss"] == pytest.approx(1.85)
    assert loaded_model.config.to_dict() == cfg.to_dict()

    sample_ids = torch.randint(0, cfg.vocab_size, (1, 12))
    with torch.no_grad():
        logits_orig, _ = model(sample_ids)
        logits_loaded, _ = loaded_model(sample_ids)
    assert torch.allclose(logits_orig, logits_loaded, atol=1e-6)

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_checkpoint(ckpt_path, device="cpu", expected_tokenizer_sha256="wrong_hash")


def test_sft_assistant_only_masking() -> None:
    """Verify SFT loss masking unmasks strictly tokens after <|lecter|> through <|turn_end|>."""
    seq = [
        BOS_ID, PERSONA_ID, 20, SCENE_ID, 21, MOOD_ID, 22,
        USER_ID, 30, 31, TURN_END_ID,
        LECTER_ID, 40, 41, 42, TURN_END_ID,
        USER_ID, 50, TURN_END_ID,
        LECTER_ID, 60, TURN_END_ID,
        EOS_ID, PAD_ID,
    ]
    labels = build_sft_labels(seq)
    expected = [
        -100, -100, -100, -100, -100, -100, -100,
        -100, -100, -100, -100,
        -100, 40, 41, 42, TURN_END_ID,
        -100, -100, -100,
        -100, 60, TURN_END_ID,
        -100, -100,
    ]
    assert labels == expected


def test_telemetry_logger_and_layer_diagnostics(tmp_path: Path) -> None:
    """Verify TrainingTelemetryLogger files and exact layer update ratio math."""
    import json

    from src.training.telemetry import (
        LayerUpdateTracker,
        TrainingTelemetryLogger,
        compute_layer_grad_norms,
        compute_layer_weight_norms,
        get_memory_allocated_mb,
    )

    torch.manual_seed(99)
    cfg = _debug_config(vocab_size=64, max_seq_len=16, n_layers=2, d_model=32, d_ff=64, dropout=0.0)
    model = LecterMicroGPT(cfg)
    optimizer = model.configure_optimizers(weight_decay=0.01, lr=1e-2)
    tracker = LayerUpdateTracker()

    x = torch.randint(1, cfg.vocab_size, (2, 12))
    y = torch.randint(1, cfg.vocab_size, (2, 12))

    optimizer.zero_grad(set_to_none=True)
    logits, _ = model(x)
    loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), y.reshape(-1))
    loss.backward()

    grad_norms = compute_layer_grad_norms(model)
    assert set(grad_norms.keys()) == {"tok_emb", "block_0", "block_1", "norm_f"}
    assert all(v > 0.0 for v in grad_norms.values())

    tracker.snapshot(model)
    optimizer.step()
    update_ratios = tracker.compute_ratios(model)
    weight_norms = compute_layer_weight_norms(model)

    assert set(update_ratios.keys()) == {"tok_emb", "block_0", "block_1", "norm_f"}
    assert all(0.0 < r < 1.0 for r in update_ratios.values())
    assert all(w > 0.0 for w in weight_norms.values())

    tel_dir = tmp_path / "telemetry"
    logger = TrainingTelemetryLogger(
        telemetry_dir=tel_dir,
        run_id="unit_test_run",
        stage="pretrain",
        model_config=cfg.to_dict(),
        train_config={"max_steps": 10, "lr": 1e-2},
        dataset_mix={"train_tokens": 1000},
        total_params=model.num_parameters(),
        device="cpu",
        max_steps=10,
    )
    rec = logger.log_metric(
        step=1,
        max_steps=10,
        stage="pretrain",
        elapsed_sec=0.5,
        train_loss=float(loss.item()),
        ema_loss=float(loss.item()),
        val_loss=2.1,
        lr=1e-2,
        weight_decay=0.01,
        grad_norm_pre_clip=1.5,
        grad_norm_post_clip=1.0,
        clip_triggered=True,
        clip_rate_pct=100.0,
        tokens_seen=24,
        tokens_per_sec=48.0,
        step_time_ms=500.0,
        fwd_bwd_time_ms=420.0,
        mem_allocated_mb=get_memory_allocated_mb(torch.device("cpu")),
        max_logit=float(logits.detach().abs().max().item()),
        logit_std=float(logits.detach().std().item()),
        layer_grad_norms=grad_norms,
        layer_weight_norms=weight_norms,
        layer_update_ratios=update_ratios,
        best_val_loss=2.1,
    )
    logger.log_samples(
        step=1,
        stage="pretrain",
        probes=[{"persona_id": "wife", "scene": "royal_chambers", "mood": "tense", "prompt": "Hi", "response": "Hello"}],
    )
    logger.set_status("completed", best_val_loss=2.1)

    run_state = json.loads((tel_dir / "current_run.json").read_text(encoding="utf-8"))
    assert run_state["run_id"] == "unit_test_run"
    assert run_state["status"] == "completed"
    assert run_state["progress_pct"] == 100.0
    assert run_state["best_val_loss"] == pytest.approx(2.1)

    metric_lines = (tel_dir / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(metric_lines) == 1
    parsed_metric = json.loads(metric_lines[0])
    assert parsed_metric["est_flops_total"] == pytest.approx(6.0 * model.num_parameters() * 24)
    assert parsed_metric["layer_update_ratios"] == rec["layer_update_ratios"]

    sample_lines = (tel_dir / "samples.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(sample_lines) == 1
    assert json.loads(sample_lines[0])["probes"][0]["persona_id"] == "wife"
