"""Stage 2: Assistant-Masked Dialogue SFT for LecterMicroGPT."""

from __future__ import annotations

import argparse
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from src.model.checkpoint import compute_file_sha256, load_checkpoint, save_checkpoint
from src.model.config import ModelConfig
from src.model.gpt import LecterMicroGPT
from src.training.dataset import PERSONAS, SFTDataset, sft_collate_fn
from src.training.pretrain import (
    get_autocast_context,
    get_cosine_lr,
    select_device,
    set_seed,
)


def set_model_dropout(model: LecterMicroGPT, dropout: float) -> None:
    """Update dropout rate across all Dropout layers and attention modules."""
    model.config.dropout = dropout
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.p = dropout
        if hasattr(module, "attn_dropout"):
            module.attn_dropout = dropout


@torch.no_grad()
def evaluate_sft(
    model: LecterMicroGPT,
    val_loader: DataLoader,
    device: torch.device,
    precision: str = "auto",
) -> dict[str, Any]:
    """Compute overall and per-persona masked SFT cross-entropy loss & perplexity."""
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    persona_loss: dict[str, float] = defaultdict(float)
    persona_tokens: dict[str, int] = defaultdict(int)
    ctx = get_autocast_context(device, precision)

    for batch in val_loader:
        x = batch["input_ids"].to(device, non_blocking=True)
        y = batch["labels"].to(device, non_blocking=True)
        personas = batch["persona_ids"]

        with ctx:
            logits, _ = model(x)
            # Per-token CE loss without reduction so we can aggregate per persona
            per_tok_loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                y.view(-1),
                ignore_index=-100,
                reduction="none",
            ).view(y.shape)

        valid_mask = y != -100
        total_loss += float(per_tok_loss.sum().item())
        total_tokens += int(valid_mask.sum().item())

        for i, p_id in enumerate(personas):
            p_valid = int(valid_mask[i].sum().item())
            if p_valid > 0:
                persona_loss[p_id] += float(per_tok_loss[i].sum().item())
                persona_tokens[p_id] += p_valid

    model.train()
    avg_loss = total_loss / max(1, total_tokens)
    avg_ppl = math.exp(min(avg_loss, 20.0))

    per_persona_ppl: dict[str, float] = {}
    for p_id in PERSONAS:
        if persona_tokens[p_id] > 0:
            p_loss = persona_loss[p_id] / persona_tokens[p_id]
            per_persona_ppl[p_id] = round(math.exp(min(p_loss, 20.0)), 3)

    # Also include any unexpected persona keys if present
    for p_id, toks in persona_tokens.items():
        if p_id not in per_persona_ppl and toks > 0:
            p_loss = persona_loss[p_id] / toks
            per_persona_ppl[p_id] = round(math.exp(min(p_loss, 20.0)), 3)

    return {
        "val_loss": avg_loss,
        "val_ppl": avg_ppl,
        "val_tokens": total_tokens,
        "per_persona_ppl": per_persona_ppl,
    }


def run_sft(cfg: dict[str, Any]) -> dict[str, Any]:
    """Execute Stage 2 assistant-masked SFT and export checkpoints/lecter_sft_best.pt."""
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    device = select_device(cfg.get("device", "auto"))
    precision = cfg.get("precision", "auto")

    tokenizer_path = Path(cfg["tokenizer_path"])
    tokenizer_sha256 = compute_file_sha256(tokenizer_path)

    init_ckpt = cfg.get("init_checkpoint")
    if init_ckpt and Path(init_ckpt).exists():
        model, init_meta = load_checkpoint(
            init_ckpt,
            device=device,
            expected_tokenizer_sha256=tokenizer_sha256,
        )
        print(
            f"[sft] Loaded Stage 1 checkpoint {init_ckpt} "
            f"(step={init_meta.get('step')}, val_loss={init_meta.get('best_val_loss')})",
            flush=True,
        )
    else:
        model_cfg = ModelConfig.from_yaml(cfg["model_config"])
        model = LecterMicroGPT(model_cfg).to(device)
        print("[sft] Initialized fresh model (no Stage 1 checkpoint found)", flush=True)

    sft_dropout = float(cfg.get("dropout", 0.15))
    set_model_dropout(model, sft_dropout)

    max_seq_len = model.config.max_seq_len
    train_ds = SFTDataset(cfg["train_jsonl"], max_seq_len=max_seq_len)
    val_ds = SFTDataset(cfg["val_jsonl"], max_seq_len=max_seq_len)

    batch_size = int(cfg.get("batch_size", 8))
    grad_accum_steps = int(cfg.get("grad_accum_steps", 4))
    epochs = int(cfg.get("epochs", 3))
    steps_per_epoch = max(1, len(train_ds) // max(1, batch_size * grad_accum_steps))
    max_steps = int(cfg.get("max_steps", epochs * steps_per_epoch))

    peak_lr = float(cfg.get("learning_rate", 2e-4))
    min_lr = float(cfg.get("min_lr", 2e-5))
    warmup_ratio = float(cfg.get("warmup_ratio", 0.10))
    warmup_steps = max(1, int(max_steps * warmup_ratio))
    weight_decay = float(cfg.get("weight_decay", 0.1))
    betas = tuple(float(b) for b in cfg.get("betas", [0.9, 0.95]))
    eps = float(cfg.get("eps", 1e-8))
    grad_clip = float(cfg.get("grad_clip", 1.0))
    label_smoothing = float(cfg.get("label_smoothing", 0.05))
    eval_interval = int(cfg.get("eval_interval", 50))
    early_stop_patience = int(cfg.get("early_stop_patience", 3))
    log_interval = int(cfg.get("log_interval", 20))

    output_dir = Path(cfg.get("output_dir", "checkpoints/sft"))
    output_dir.mkdir(parents=True, exist_ok=True)
    best_export_path = Path(cfg.get("best_export_path", "checkpoints/lecter_sft_best.pt"))

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=len(train_ds) >= batch_size,
        collate_fn=sft_collate_fn,
        num_workers=0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        collate_fn=sft_collate_fn,
        num_workers=0,
    )

    optimizer = model.configure_optimizers(
        weight_decay=weight_decay,
        lr=peak_lr,
        betas=betas,
        eps=eps,
    )

    print(
        f"[sft] device={device} params={model.num_parameters():,} "
        f"train_convs={len(train_ds):,} val_convs={len(val_ds):,} "
        f"max_steps={max_steps} dropout={sft_dropout} label_smoothing={label_smoothing}",
        flush=True,
    )

    # Initial baseline eval before SFT steps
    init_eval = evaluate_sft(model, val_loader, device, precision=precision)
    print(
        f"[sft] BASELINE val_loss={init_eval['val_loss']:.4f} "
        f"val_ppl={init_eval['val_ppl']:.2f} per_persona={init_eval['per_persona_ppl']}",
        flush=True,
    )

    best_val_loss = float("inf")
    best_metrics: dict[str, Any] = {}
    worse_streak = 0
    tokens_seen = 0
    train_iter = iter(train_loader)
    ctx = get_autocast_context(device, precision)
    t0 = time.time()
    running_loss = 0.0
    running_count = 0
    final_step = 0

    model.train()
    for step in range(1, max_steps + 1):
        final_step = step
        lr = get_cosine_lr(step - 1, max_steps, peak_lr, min_lr, warmup_steps)
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0

        for _ in range(grad_accum_steps):
            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                batch = next(train_iter)

            x = batch["input_ids"].to(device, non_blocking=True)
            y = batch["labels"].to(device, non_blocking=True)

            with ctx:
                logits, _ = model(x)
                loss = F.cross_entropy(
                    logits.view(-1, logits.size(-1)),
                    y.view(-1),
                    ignore_index=-100,
                    label_smoothing=label_smoothing,
                )
                scaled_loss = loss / grad_accum_steps

            scaled_loss.backward()
            step_loss += float(loss.item()) / grad_accum_steps
            tokens_seen += int((y != -100).sum().item())

        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        running_loss += step_loss
        running_count += 1

        if step % log_interval == 0 or step == 1:
            elapsed = time.time() - t0
            avg_train_loss = running_loss / max(1, running_count)
            print(
                f"[sft] step={step}/{max_steps} lr={lr:.2e} "
                f"train_loss={avg_train_loss:.4f} lecter_tokens={tokens_seen:,} "
                f"elapsed={elapsed:.1f}s",
                flush=True,
            )
            running_loss = 0.0
            running_count = 0

        if step % eval_interval == 0 or step == max_steps:
            eval_res = evaluate_sft(model, val_loader, device, precision=precision)
            val_loss = eval_res["val_loss"]
            val_ppl = eval_res["val_ppl"]

            is_best = val_loss < best_val_loss
            if is_best:
                best_val_loss = val_loss
                worse_streak = 0
                best_metrics = {
                    "val_loss": round(val_loss, 4),
                    "val_ppl": round(val_ppl, 3),
                    "per_persona_ppl": eval_res["per_persona_ppl"],
                }
            else:
                worse_streak += 1

            metrics = {
                "val_loss": round(val_loss, 4),
                "val_ppl": round(val_ppl, 3),
                "train_loss": round(step_loss, 4),
                "per_persona_ppl": eval_res["per_persona_ppl"],
            }
            print(
                f"[sft] EVAL step={step} val_loss={val_loss:.4f} val_ppl={val_ppl:.2f} "
                f"best={best_val_loss:.4f} streak={worse_streak}/{early_stop_patience} "
                f"per_persona={eval_res['per_persona_ppl']} {'*BEST*' if is_best else ''}",
                flush=True,
            )

            save_checkpoint(
                output_dir / "latest.pt",
                model=model,
                tokenizer_sha256=tokenizer_sha256,
                stage="sft",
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
                    stage="sft",
                    step=step,
                    tokens_seen=tokens_seen,
                    best_val_loss=best_val_loss,
                    metrics=metrics,
                )
                save_checkpoint(
                    best_export_path,
                    model=model,
                    tokenizer_sha256=tokenizer_sha256,
                    stage="sft",
                    step=step,
                    tokens_seen=tokens_seen,
                    best_val_loss=best_val_loss,
                    metrics=metrics,
                )

            if early_stop_patience > 0 and worse_streak >= early_stop_patience:
                print(
                    f"[sft] Early stopping triggered at step {step} "
                    f"(val_loss rose {worse_streak} consecutive intervals)",
                    flush=True,
                )
                break

    return {
        "best_checkpoint": str(best_export_path),
        "best_val_loss": best_val_loss,
        "best_val_ppl": math.exp(min(best_val_loss, 20.0)),
        "best_metrics": best_metrics,
        "tokens_seen": tokens_seen,
        "steps": final_step,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 Dialogue SFT for LecterMicroGPT")
    parser.add_argument("--config", type=str, default="configs/train_sft.yaml")
    parser.add_argument("--init-checkpoint", type=str, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum-steps", type=int, default=None)
    parser.add_argument("--best-export-path", type=str, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--precision", type=str, default="auto")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    if args.init_checkpoint is not None:
        cfg["init_checkpoint"] = args.init_checkpoint
    if args.max_steps is not None:
        cfg["max_steps"] = args.max_steps
    if args.batch_size is not None:
        cfg["batch_size"] = args.batch_size
    if args.grad_accum_steps is not None:
        cfg["grad_accum_steps"] = args.grad_accum_steps
    if args.best_export_path is not None:
        cfg["best_export_path"] = args.best_export_path
    cfg["device"] = args.device
    cfg["precision"] = args.precision

    summary = run_sft(cfg)
    print(f"[sft] COMPLETE: {summary}", flush=True)


if __name__ == "__main__":
    main()
