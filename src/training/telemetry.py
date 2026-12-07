"""Frontier-Lab training telemetry logger, layer diagnostics, and live sample probes."""

from __future__ import annotations

import datetime as dt
import json
import math
import os
import platform
import resource
from pathlib import Path
from typing import Any

import torch
from tokenizers import Tokenizer

from src.model.gpt import LecterMicroGPT

LIVE_SAMPLE_PROBES: list[dict[str, str]] = [
    {
        "persona_id": "citizen",
        "scene": "throne_room",
        "mood": "warm",
        "prompt": "Tell me in plain words why winter makes trade across the mountains harder.",
    },
    {
        "persona_id": "wife",
        "scene": "royal_chambers",
        "mood": "tense",
        "prompt": "You smell of pine smoke and southern wine, Lecter. Neither grows in the Frostmarch.",
    },
    {
        "persona_id": "army_chief",
        "scene": "war_tent",
        "mood": "strategic",
        "prompt": "Scouts put three hundred riders across the Red River ford. Do we hit them at first light or hold the ridge?",
    },
]


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def get_memory_allocated_mb(device: torch.device) -> float:
    """Return allocated accelerator memory (or process RSS on CPU) in MB."""
    try:
        if device.type == "cuda" and torch.cuda.is_available():
            return round(torch.cuda.memory_allocated(device) / (1024.0 * 1024.0), 2)
        if device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "current_allocated_memory"):
            return round(torch.mps.current_allocated_memory() / (1024.0 * 1024.0), 2)
    except Exception:
        pass
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if platform.system() == "Darwin":
        return round(rss / (1024.0 * 1024.0), 2)
    return round(rss / 1024.0, 2)


def _iter_layer_groups(model: LecterMicroGPT) -> list[tuple[str, list[torch.nn.Parameter]]]:
    """Group unique model parameters into tok_emb, block_0..block_N, norm_f."""
    groups: list[tuple[str, list[torch.nn.Parameter]]] = []
    seen: set[int] = set()

    def _unique(params) -> list[torch.nn.Parameter]:
        out: list[torch.nn.Parameter] = []
        for p in params:
            if id(p) not in seen:
                seen.add(id(p))
                out.append(p)
        return out

    groups.append(("tok_emb", _unique(model.tok_emb.parameters())))
    for idx, block in enumerate(model.layers):
        groups.append((f"block_{idx}", _unique(block.parameters())))
    groups.append(("norm_f", _unique(model.norm_f.parameters())))
    if not model.config.tie_embeddings:
        lm_params = _unique(model.lm_head.parameters())
        if lm_params:
            groups.append(("lm_head", lm_params))
    return groups


@torch.no_grad()
def compute_layer_grad_norms(model: LecterMicroGPT) -> dict[str, float]:
    """Compute per-layer L2 gradient norm across tok_emb, block_0..N, norm_f."""
    norms: dict[str, float] = {}
    for name, params in _iter_layer_groups(model):
        sq_sum = 0.0
        for p in params:
            if p.grad is not None:
                g = p.grad.detach().float()
                sq_sum += float(g.pow(2).sum().item())
        norms[name] = round(math.sqrt(sq_sum), 6)
    return norms


@torch.no_grad()
def compute_layer_weight_norms(model: LecterMicroGPT) -> dict[str, float]:
    """Compute per-layer L2 weight norm across tok_emb, block_0..N, norm_f."""
    norms: dict[str, float] = {}
    for name, params in _iter_layer_groups(model):
        sq_sum = 0.0
        for p in params:
            w = p.detach().float()
            sq_sum += float(w.pow(2).sum().item())
        norms[name] = round(math.sqrt(sq_sum), 6)
    return norms


class LayerUpdateTracker:
    """Snapshots weights before optimizer.step() to compute ||W_t - W_{t-1}|| / (||W_{t-1}|| + 1e-12)."""

    def __init__(self) -> None:
        self._snapshots: dict[str, list[torch.Tensor]] = {}

    @torch.no_grad()
    def snapshot(self, model: LecterMicroGPT) -> None:
        self._snapshots = {}
        for name, params in _iter_layer_groups(model):
            self._snapshots[name] = [p.detach().float().clone() for p in params]

    @torch.no_grad()
    def compute_ratios(self, model: LecterMicroGPT) -> dict[str, float]:
        if not self._snapshots:
            return {}
        ratios: dict[str, float] = {}
        for name, params in _iter_layer_groups(model):
            prev_list = self._snapshots.get(name)
            if not prev_list or len(prev_list) != len(params):
                ratios[name] = 0.0
                continue
            delta_sq = 0.0
            prev_sq = 0.0
            for p_cur, p_prev in zip(params, prev_list):
                cur_f = p_cur.detach().float()
                diff = cur_f - p_prev
                delta_sq += float(diff.pow(2).sum().item())
                prev_sq += float(p_prev.pow(2).sum().item())
            ratio = math.sqrt(delta_sq) / (math.sqrt(prev_sq) + 1e-12)
            ratios[name] = round(ratio, 8)
        self._snapshots = {}
        return ratios


class TrainingTelemetryLogger:
    """Writes atomic current_run.json, streaming metrics.jsonl, and samples.jsonl."""

    def __init__(
        self,
        telemetry_dir: str | Path = "logs/training",
        run_id: str | None = None,
        stage: str = "pretrain",
        model_config: dict[str, Any] | None = None,
        train_config: dict[str, Any] | None = None,
        dataset_mix: dict[str, Any] | None = None,
        total_params: int = 0,
        device: str = "cpu",
        max_steps: int = 0,
        reset_logs: bool = True,
    ) -> None:
        self.telemetry_dir = Path(telemetry_dir)
        self.telemetry_dir.mkdir(parents=True, exist_ok=True)

        self.run_file = self.telemetry_dir / "current_run.json"
        self.metrics_file = self.telemetry_dir / "metrics.jsonl"
        self.samples_file = self.telemetry_dir / "samples.jsonl"

        self.run_id = run_id or f"{stage}_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.stage = stage
        self.started_at = utc_now_iso()
        self.total_params = int(total_params)
        self.device = str(device)
        self.max_steps = int(max_steps)

        if reset_logs:
            self.metrics_file.write_text("", encoding="utf-8")
            self.samples_file.write_text("", encoding="utf-8")

        self.state: dict[str, Any] = {
            "run_id": self.run_id,
            "status": "preparing",
            "stage": self.stage,
            "started_at": self.started_at,
            "updated_at": self.started_at,
            "model_config": dict(model_config or {}),
            "train_config": dict(train_config or {}),
            "dataset_mix": dict(dataset_mix or {}),
            "total_params": self.total_params,
            "device": self.device,
            "current_step": 0,
            "max_steps": self.max_steps,
            "progress_pct": 0.0,
            "eta_seconds": None,
            "tokens_seen": 0,
            "best_val_loss": None,
            "latest_metrics": {},
        }
        self._write_run_state()

    def _write_run_state(self) -> None:
        self.state["updated_at"] = utc_now_iso()
        tmp_path = self.run_file.with_suffix(".json.tmp")
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(self.state, f, indent=2, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, self.run_file)

    def set_status(
        self,
        status: str,
        stage: str | None = None,
        best_val_loss: float | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        self.state["status"] = status
        if stage is not None:
            self.state["stage"] = stage
            self.stage = stage
        if best_val_loss is not None and math.isfinite(best_val_loss):
            self.state["best_val_loss"] = round(float(best_val_loss), 4)
        if status == "completed":
            self.state["progress_pct"] = 100.0
            self.state["eta_seconds"] = 0.0
        if extra:
            self.state.update(extra)
        self._write_run_state()

    def log_metric(
        self,
        *,
        step: int,
        max_steps: int,
        stage: str,
        elapsed_sec: float,
        train_loss: float,
        ema_loss: float,
        val_loss: float | None,
        lr: float,
        weight_decay: float,
        grad_norm_pre_clip: float,
        grad_norm_post_clip: float,
        clip_triggered: bool,
        clip_rate_pct: float,
        tokens_seen: int,
        tokens_per_sec: float,
        step_time_ms: float,
        fwd_bwd_time_ms: float,
        mem_allocated_mb: float,
        max_logit: float,
        logit_std: float,
        layer_grad_norms: dict[str, float],
        layer_weight_norms: dict[str, float],
        layer_update_ratios: dict[str, float],
        best_val_loss: float | None = None,
    ) -> dict[str, Any]:
        """Append one full telemetry record to metrics.jsonl and update current_run.json."""
        est_flops_total = 6.0 * float(self.total_params) * float(tokens_seen)
        est_tflops_per_sec = (6.0 * float(self.total_params) * float(tokens_per_sec)) / 1e12

        train_ppl = math.exp(min(float(train_loss), 20.0))
        val_ppl = math.exp(min(float(val_loss), 20.0)) if val_loss is not None else None

        record: dict[str, Any] = {
            "step": int(step),
            "max_steps": int(max_steps),
            "stage": stage,
            "timestamp": utc_now_iso(),
            "elapsed_sec": round(float(elapsed_sec), 3),
            "train_loss": round(float(train_loss), 5),
            "ema_loss": round(float(ema_loss), 5),
            "val_loss": round(float(val_loss), 5) if val_loss is not None else None,
            "train_ppl": round(train_ppl, 3),
            "val_ppl": round(val_ppl, 3) if val_ppl is not None else None,
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "grad_norm_pre_clip": round(float(grad_norm_pre_clip), 5),
            "grad_norm_post_clip": round(float(grad_norm_post_clip), 5),
            "clip_triggered": bool(clip_triggered),
            "clip_rate_pct": round(float(clip_rate_pct), 2),
            "tokens_seen": int(tokens_seen),
            "tokens_per_sec": round(float(tokens_per_sec), 2),
            "step_time_ms": round(float(step_time_ms), 2),
            "fwd_bwd_time_ms": round(float(fwd_bwd_time_ms), 2),
            "est_flops_total": est_flops_total,
            "est_tflops_per_sec": round(est_tflops_per_sec, 4),
            "mem_allocated_mb": round(float(mem_allocated_mb), 2),
            "max_logit": round(float(max_logit), 4),
            "logit_std": round(float(logit_std), 4),
            "layer_grad_norms": layer_grad_norms,
            "layer_weight_norms": layer_weight_norms,
            "layer_update_ratios": layer_update_ratios,
        }

        with open(self.metrics_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()

        progress_pct = round(100.0 * min(step, max_steps) / max(1, max_steps), 2)
        remaining_steps = max(0, max_steps - step)
        sec_per_step = elapsed_sec / max(1, step)
        eta_seconds = round(remaining_steps * sec_per_step, 1)

        self.state["status"] = stage
        self.state["stage"] = stage
        self.state["current_step"] = int(step)
        self.state["max_steps"] = int(max_steps)
        self.state["progress_pct"] = progress_pct
        self.state["eta_seconds"] = eta_seconds
        self.state["tokens_seen"] = int(tokens_seen)
        if best_val_loss is not None and math.isfinite(best_val_loss):
            self.state["best_val_loss"] = round(float(best_val_loss), 4)
        self.state["latest_metrics"] = record
        self._write_run_state()
        return record

    def log_samples(
        self,
        *,
        step: int,
        stage: str,
        probes: list[dict[str, str]],
    ) -> dict[str, Any]:
        """Append live generated sample probes to samples.jsonl."""
        entry = {
            "step": int(step),
            "stage": stage,
            "timestamp": utc_now_iso(),
            "probes": probes,
        }
        with open(self.samples_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            f.flush()
        return entry


@torch.no_grad()
def run_live_sample_probes(
    model: LecterMicroGPT,
    tokenizer_path: str | Path,
    device: torch.device,
    probes: list[dict[str, str]] | None = None,
    max_new_tokens: int = 64,
    temperature: float = 0.7,
    top_p: float = 0.9,
) -> list[dict[str, str]]:
    """Run lightweight live sample probes during training eval intervals."""
    from src.training.evaluate import generate_reply

    tok_file = Path(tokenizer_path)
    if not tok_file.exists():
        return []

    tokenizer = Tokenizer.from_file(str(tok_file))
    was_training = model.training
    model.eval()

    results: list[dict[str, str]] = []
    for probe in (probes or LIVE_SAMPLE_PROBES):
        prompt_text = (
            f"<|bos|><|persona|>{probe['persona_id']}"
            f"<|scene|>{probe['scene']}<|mood|>{probe['mood']}\n"
            f"<|user|>{probe['prompt']}<|turn_end|>\n"
            f"<|lecter|>"
        )
        gen = generate_reply(
            model=model,
            tokenizer=tokenizer,
            prompt_text=prompt_text,
            device=device,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
        )
        results.append(
            {
                "persona_id": probe["persona_id"],
                "scene": probe["scene"],
                "mood": probe["mood"],
                "prompt": probe["prompt"],
                "response": gen["text"],
            }
        )

    if was_training:
        model.train()
    return results
