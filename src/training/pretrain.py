"""Stage 1: Base Causal LM Pretraining on packed uint16 token streams."""

from __future__ import annotations

import argparse
import contextlib
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from src.model.checkpoint import compute_file_sha256, load_checkpoint, save_checkpoint
from src.model.config import ModelConfig
from src.model.gpt import LecterMicroGPT
from src.training.dataset import PretrainMemmapDataset
from src.training.telemetry import (
    LayerUpdateTracker,
    TrainingTelemetryLogger,
    compute_layer_grad_norms,
    compute_layer_weight_norms,
    get_memory_allocated_mb,
    run_live_sample_probes,
)


def select_device(preferred: str = "auto") -> torch.device:
    """Select best available accelerator (CUDA > MPS > CPU) unless overridden."""
    if preferred != "auto":
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_autocast_context(device: torch.device, precision: str = "auto"):
    """Return an autocast context manager appropriate for the device."""
    if precision == "fp32":
        return contextlib.nullcontext()
    if device.type == "cuda":
        if precision in ("auto", "bf16") and torch.cuda.is_bf16_supported():
            return torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if precision == "fp16":
            return torch.amp.autocast("cuda", dtype=torch.float16)
    elif device.type == "mps" and precision == "bf16":
        return torch.amp.autocast("mps", dtype=torch.bfloat16)
    elif device.type == "mps" and precision == "fp16":
        return torch.amp.autocast("mps", dtype=torch.float16)
    return contextlib.nullcontext()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_cosine_lr(
    step: int,
    max_steps: int,
    peak_lr: float,
    min_lr: float,
    warmup_steps: int,
) -> float:
    """Linear warmup followed by cosine decay to min_lr."""
    if step < warmup_steps:
        return peak_lr * float(step + 1) / float(max(1, warmup_steps))
    if step >= max_steps:
        return min_lr
    progress = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (peak_lr - min_lr)


@torch.no_grad()
def evaluate_pretrain(
    model: LecterMicroGPT,
    val_loader: DataLoader,
    device: torch.device,
    max_batches: int = 30,
    precision: str = "auto",
) -> tuple[float, float]:
    """Evaluate average cross-entropy loss and perplexity on validation batches."""
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    ctx = get_autocast_context(device, precision)

    for batch_idx, (x, y) in enumerate(val_loader):
        if batch_idx >= max_batches:
            break
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with ctx:
            logits, _ = model(x)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                y.reshape(-1),
                ignore_index=-100,
                reduction="sum",
            )
        valid = int((y != -100).sum().item())
        total_loss += float(loss.item())
        total_tokens += valid

    model.train()
    avg_loss = total_loss / max(1, total_tokens)
    ppl = math.exp(min(avg_loss, 20.0))
    return avg_loss, ppl


def run_pretrain(cfg: dict[str, Any]) -> dict[str, Any]:
    """Execute Stage 1 pretraining with live Frontier-Lab telemetry and return summary metrics."""
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    device = select_device(cfg.get("device", "auto"))
    precision = cfg.get("precision", "auto")

    model_cfg = ModelConfig.from_yaml(cfg["model_config"])
    if "dropout" in cfg:
        model_cfg.dropout = float(cfg["dropout"])

    tokenizer_path = Path(cfg["tokenizer_path"])
    tokenizer_sha256 = compute_file_sha256(tokenizer_path)

    train_ds = PretrainMemmapDataset(cfg["train_bin"], seq_len=model_cfg.max_seq_len)
    val_ds = PretrainMemmapDataset(cfg["val_bin"], seq_len=model_cfg.max_seq_len)

    batch_size = int(cfg.get("batch_size", 16))
    grad_accum_steps = int(cfg.get("grad_accum_steps", 2))
    max_steps = int(cfg.get("max_steps", 1200))
    peak_lr = float(cfg.get("learning_rate", 8e-4))
    min_lr = float(cfg.get("min_lr", 8e-5))
    warmup_ratio = float(cfg.get("warmup_ratio", 0.05))
    warmup_steps = max(1, int(max_steps * warmup_ratio))
    weight_decay = float(cfg.get("weight_decay", 0.1))
    betas = tuple(float(b) for b in cfg.get("betas", [0.9, 0.95]))
    eps = float(cfg.get("eps", 1e-8))
    grad_clip = float(cfg.get("grad_clip", 1.0))
    eval_interval = int(cfg.get("eval_interval", 100))
    eval_batches = int(cfg.get("eval_batches", 30))
    log_interval = int(cfg.get("log_interval", 5))
    output_dir = Path(cfg.get("output_dir", "checkpoints/pretrain"))
    output_dir.mkdir(parents=True, exist_ok=True)
    telemetry_dir = cfg.get("telemetry_dir", "logs/training")

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0,
    )

    resume_path = cfg.get("resume_from")
    start_step = 0
    tokens_seen = 0
    best_val_loss = float("inf")

    if resume_path:
        model, meta = load_checkpoint(
            resume_path,
            device=device,
            expected_tokenizer_sha256=tokenizer_sha256,
        )
        start_step = int(meta.get("step", 0))
        tokens_seen = int(meta.get("tokens_seen", 0))
        if meta.get("best_val_loss") is not None:
            best_val_loss = float(meta["best_val_loss"])
    else:
        model = LecterMicroGPT(model_cfg).to(device)

    optimizer = model.configure_optimizers(
        weight_decay=weight_decay,
        lr=peak_lr,
        betas=betas,
        eps=eps,
    )
    if resume_path and "optimizer_state_dict" in meta:
        optimizer.load_state_dict(meta["optimizer_state_dict"])

    dataset_mix = cfg.get("dataset_mix") or {
        "train_bin": str(cfg["train_bin"]),
        "val_bin": str(cfg["val_bin"]),
        "train_tokens": int(train_ds.total_tokens),
        "val_tokens": int(val_ds.total_tokens),
        "train_chunks": len(train_ds),
        "val_chunks": len(val_ds),
    }
    train_config_summary = {
        "batch_size": batch_size,
        "grad_accum_steps": grad_accum_steps,
        "eff_batch_tokens": batch_size * grad_accum_steps * model_cfg.max_seq_len,
        "max_steps": max_steps,
        "learning_rate": peak_lr,
        "min_lr": min_lr,
        "warmup_ratio": warmup_ratio,
        "weight_decay": weight_decay,
        "grad_clip": grad_clip,
        "dropout": model_cfg.dropout,
        "precision": precision,
        "log_interval": log_interval,
        "eval_interval": eval_interval,
    }

    telemetry = TrainingTelemetryLogger(
        telemetry_dir=telemetry_dir,
        run_id=cfg.get("run_id"),
        stage="pretrain",
        model_config=model.config.to_dict(),
        train_config=train_config_summary,
        dataset_mix=dataset_mix,
        total_params=model.num_parameters(),
        device=str(device),
        max_steps=max_steps,
        reset_logs=not bool(cfg.get("append_telemetry", False)),
    )
    update_tracker = LayerUpdateTracker()

    print(
        f"[pretrain] device={device} params={model.num_parameters():,} "
        f"train_chunks={len(train_ds):,} val_chunks={len(val_ds):,} "
        f"max_steps={max_steps} eff_batch_tokens={batch_size * grad_accum_steps * model_cfg.max_seq_len:,}",
        flush=True,
    )

    train_iter = iter(train_loader)
    ctx = get_autocast_context(device, precision)
    t0 = time.time()
    ema_loss: float | None = None
    clipped_steps = 0
    total_opt_steps = 0

    try:
        telemetry.set_status("pretrain", stage="pretrain")
        model.train()

        for step in range(start_step + 1, max_steps + 1):
            step_t0 = time.perf_counter()
            lr = get_cosine_lr(step - 1, max_steps, peak_lr, min_lr, warmup_steps)
            for group in optimizer.param_groups:
                group["lr"] = lr

            is_log_step = (step % log_interval == 0) or (step == 1)
            is_eval_step = (step % eval_interval == 0) or (step == max_steps)
            capture_diag = is_log_step or is_eval_step

            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            max_logit = 0.0
            logit_std = 0.0

            fwd_bwd_t0 = time.perf_counter()
            for micro_idx in range(grad_accum_steps):
                try:
                    x, y = next(train_iter)
                except StopIteration:
                    train_iter = iter(train_loader)
                    x, y = next(train_iter)

                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)

                with ctx:
                    logits, _ = model(x)
                    loss = F.cross_entropy(
                        logits.reshape(-1, logits.size(-1)),
                        y.reshape(-1),
                        ignore_index=-100,
                    )
                    scaled_loss = loss / grad_accum_steps

                if capture_diag and micro_idx == grad_accum_steps - 1:
                    with torch.no_grad():
                        logits_f = logits.detach().float()
                        max_logit = float(logits_f.abs().max().item())
                        logit_std = float(logits_f.std().item())

                scaled_loss.backward()
                step_loss += float(loss.item()) / grad_accum_steps
                tokens_seen += int(x.numel())

            fwd_bwd_time_ms = (time.perf_counter() - fwd_bwd_t0) * 1000.0

            if grad_clip > 0:
                grad_norm_pre_clip = float(
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip).item()
                )
                clip_triggered = grad_norm_pre_clip > grad_clip
                grad_norm_post_clip = min(grad_norm_pre_clip, grad_clip)
            else:
                sq_sum = sum(
                    float(p.grad.detach().float().pow(2).sum().item())
                    for p in model.parameters()
                    if p.grad is not None
                )
                grad_norm_pre_clip = math.sqrt(sq_sum)
                grad_norm_post_clip = grad_norm_pre_clip
                clip_triggered = False

            total_opt_steps += 1
            if clip_triggered:
                clipped_steps += 1
            clip_rate_pct = 100.0 * clipped_steps / max(1, total_opt_steps)

            layer_grad_norms: dict[str, float] = {}
            layer_weight_norms: dict[str, float] = {}
            layer_update_ratios: dict[str, float] = {}

            if capture_diag:
                layer_grad_norms = compute_layer_grad_norms(model)
                update_tracker.snapshot(model)

            optimizer.step()

            if capture_diag:
                layer_update_ratios = update_tracker.compute_ratios(model)
                layer_weight_norms = compute_layer_weight_norms(model)

            step_time_ms = (time.perf_counter() - step_t0) * 1000.0
            ema_loss = step_loss if ema_loss is None else (0.9 * ema_loss + 0.1 * step_loss)
            elapsed = time.time() - t0
            tok_per_sec = tokens_seen / max(elapsed, 1e-6)

            val_loss: float | None = None
            val_ppl: float | None = None

            if is_eval_step:
                val_loss, val_ppl = evaluate_pretrain(
                    model, val_loader, device, max_batches=eval_batches, precision=precision
                )
                is_best = val_loss < best_val_loss
                if is_best:
                    best_val_loss = val_loss

                metrics = {
                    "val_loss": round(val_loss, 4),
                    "val_ppl": round(val_ppl, 3),
                    "train_loss": round(step_loss, 4),
                }
                print(
                    f"[pretrain] EVAL step={step} val_loss={val_loss:.4f} "
                    f"val_ppl={val_ppl:.2f} best={best_val_loss:.4f} {'*BEST*' if is_best else ''}",
                    flush=True,
                )
                save_checkpoint(
                    output_dir / "latest.pt",
                    model=model,
                    tokenizer_sha256=tokenizer_sha256,
                    stage="pretrain",
                    step=step,
                    tokens_seen=tokens_seen,
                    best_val_loss=best_val_loss,
                    metrics=metrics,
                    optimizer=optimizer,
                )
                if is_best:
                    save_checkpoint(
                        output_dir / "best.pt",
                        model=model,
                        tokenizer_sha256=tokenizer_sha256,
                        stage="pretrain",
                        step=step,
                        tokens_seen=tokens_seen,
                        best_val_loss=best_val_loss,
                        metrics=metrics,
                    )

                probes = run_live_sample_probes(model, tokenizer_path, device)
                if probes:
                    telemetry.log_samples(step=step, stage="pretrain", probes=probes)

            if capture_diag:
                telemetry.log_metric(
                    step=step,
                    max_steps=max_steps,
                    stage="pretrain",
                    elapsed_sec=elapsed,
                    train_loss=step_loss,
                    ema_loss=ema_loss,
                    val_loss=val_loss,
                    lr=lr,
                    weight_decay=weight_decay,
                    grad_norm_pre_clip=grad_norm_pre_clip,
                    grad_norm_post_clip=grad_norm_post_clip,
                    clip_triggered=clip_triggered,
                    clip_rate_pct=clip_rate_pct,
                    tokens_seen=tokens_seen,
                    tokens_per_sec=tok_per_sec,
                    step_time_ms=step_time_ms,
                    fwd_bwd_time_ms=fwd_bwd_time_ms,
                    mem_allocated_mb=get_memory_allocated_mb(device),
                    max_logit=max_logit,
                    logit_std=logit_std,
                    layer_grad_norms=layer_grad_norms,
                    layer_weight_norms=layer_weight_norms,
                    layer_update_ratios=layer_update_ratios,
                    best_val_loss=best_val_loss if math.isfinite(best_val_loss) else None,
                )
                print(
                    f"[pretrain] step={step}/{max_steps} lr={lr:.2e} "
                    f"train_loss={step_loss:.4f} ema={ema_loss:.4f} "
                    f"gnorm={grad_norm_pre_clip:.3f} tok/s={tok_per_sec:,.0f} "
                    f"elapsed={elapsed:.1f}s",
                    flush=True,
                )

        telemetry.set_status("completed", stage="pretrain", best_val_loss=best_val_loss)
    except Exception:
        telemetry.set_status("failed", stage="pretrain")
        raise

    return {
        "best_checkpoint": str(output_dir / "best.pt"),
        "best_val_loss": best_val_loss,
        "best_val_ppl": math.exp(min(best_val_loss, 20.0)),
        "tokens_seen": tokens_seen,
        "steps": max_steps,
        "telemetry_dir": str(telemetry_dir),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1 Pretraining for LecterMicroGPT")
    parser.add_argument("--config", type=str, default="configs/train_pretrain.yaml")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum-steps", type=int, default=None)
    parser.add_argument("--log-interval", type=int, default=5)
    parser.add_argument("--eval-interval", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--telemetry-dir", type=str, default="logs/training")
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--append-telemetry", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--precision", type=str, default="auto")
    parser.add_argument("--resume-from", type=str, default=None)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    if args.max_steps is not None:
        cfg["max_steps"] = args.max_steps
    if args.batch_size is not None:
        cfg["batch_size"] = args.batch_size
    if args.grad_accum_steps is not None:
        cfg["grad_accum_steps"] = args.grad_accum_steps
    if args.log_interval is not None:
        cfg["log_interval"] = args.log_interval
    if args.eval_interval is not None:
        cfg["eval_interval"] = args.eval_interval
    if args.output_dir is not None:
        cfg["output_dir"] = args.output_dir
    cfg["telemetry_dir"] = args.telemetry_dir
    if args.run_id is not None:
        cfg["run_id"] = args.run_id
    cfg["append_telemetry"] = args.append_telemetry
    cfg["device"] = args.device
    cfg["precision"] = args.precision
    if args.resume_from is not None:
        cfg["resume_from"] = args.resume_from

    summary = run_pretrain(cfg)
    print(f"[pretrain] COMPLETE: {summary}", flush=True)


if __name__ == "__main__":
    main()
