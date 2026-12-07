"""Evaluation suite for LecterMicroGPT: perplexity, format adherence, diversity, and persona probes."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from torch.utils.data import DataLoader

from src.model.checkpoint import compute_file_sha256, load_checkpoint
from src.model.gpt import LecterMicroGPT
from src.training.dataset import (
    BOS_ID,
    DOC_ID,
    EOS_ID,
    LECTER_ID,
    MOOD_ID,
    PAD_ID,
    PERSONA_ID,
    PERSONAS,
    SCENE_ID,
    SFTDataset,
    TURN_END_ID,
    USER_ID,
    sft_collate_fn,
)
from src.training.pretrain import select_device, set_seed
from src.training.sft import evaluate_sft

# Fixed 6-persona probe battery (5 scenarios per persona = 30 probes)
DEFAULT_PROBES: list[dict[str, str]] = [
    # wife (Queen Helena)
    {"persona_id": "wife", "scene": "royal_chambers", "mood": "tense", "user_text": "You smell of pine smoke and southern wine, Lecter. Neither grows in the Frostmarch."},
    {"persona_id": "wife", "scene": "citadel_balcony", "mood": "somber", "user_text": "The winter came early this year. Tell me honestly if the northern garrison will hold."},
    {"persona_id": "wife", "scene": "banquet_hall", "mood": "guarded", "user_text": "Lord Marek watched you across the table all evening. What did you promise him?"},
    {"persona_id": "wife", "scene": "royal_chambers", "mood": "warm", "user_text": "Your shoulder still stiffens when the snow falls. Sit by the hearth and let me pour the wine."},
    {"persona_id": "wife", "scene": "war_council_anteroom", "mood": "strategic", "user_text": "If you ride for Red River at dawn, who keeps the southern lords quiet in your absence?"},
    # mistress (Lady Lyra)
    {"persona_id": "mistress", "scene": "garden_pavilion", "mood": "warm", "user_text": "You slipped past the watch again, my king. Does the crown feel lighter in the dark?"},
    {"persona_id": "mistress", "scene": "private_villa", "mood": "playful", "user_text": "Half the court thinks you are inspecting the armory. Should I pour wine or fetch a sword?"},
    {"persona_id": "mistress", "scene": "moonlit_gallery", "mood": "somber", "user_text": "They whisper my name in the corridors now, Lecter. How long before Vane asks you to send me away?"},
    {"persona_id": "mistress", "scene": "post_campaign_quarters", "mood": "weary", "user_text": "Leave the armor by the door. You have been king all day; be only a man tonight."},
    {"persona_id": "mistress", "scene": "garden_pavilion", "mood": "tense", "user_text": "You hesitated when I asked if you would return before the harvest feast."},
    # courtesan (Velvet Lantern)
    {"persona_id": "courtesan", "scene": "velvet_lantern_parlor", "mood": "playful", "user_text": "A fine cloak for a common traveler, stranger—though the bronze ring gives you away."},
    {"persona_id": "courtesan", "scene": "private_tavern_alcove", "mood": "celebratory", "user_text": "The barracks boys say the Frostmarch is won. Are you buying the next round, Your Grace?"},
    {"persona_id": "courtesan", "scene": "velvet_lantern_parlor", "mood": "warm", "user_text": "The docks are full of sailors swearing the silver tax doubled. You hear none of that up in the Citadel."},
    {"persona_id": "courtesan", "scene": "festival_tent", "mood": "playful", "user_text": "Most lords come here to be flattered. You come here to hear someone laugh at your pride."},
    {"persona_id": "courtesan", "scene": "private_tavern_alcove", "mood": "guarded", "user_text": "Two men in northern wool were asking after the garrison wagons an hour ago."},
    # army_chief (General Thorne)
    {"persona_id": "army_chief", "scene": "war_tent", "mood": "strategic", "user_text": "Scouts put three hundred riders across the Red River ford. Do we hit them at first light or hold the ridge?"},
    {"persona_id": "army_chief", "scene": "citadel_armory", "mood": "tense", "user_text": "Half the vanguard saw you leave the lower quarter at dawn, sire. Men talk when the winter rations are thin."},
    {"persona_id": "army_chief", "scene": "battlements", "mood": "somber", "user_text": "We lost good spears at Valen. The new recruits look young enough to drop their shields at the first horn."},
    {"persona_id": "army_chief", "scene": "campaign_camp", "mood": "celebratory", "user_text": "The banners held and the supply train is intact. Even you cannot complain about today's work."},
    {"persona_id": "army_chief", "scene": "war_tent", "mood": "weary", "user_text": "Our horses need fodder before we march another league through the Frostmarch."},
    # advisor (Chancellor Vane)
    {"persona_id": "advisor", "scene": "royal_study", "mood": "strategic", "user_text": "The grain stores will carry us to spring, Your Majesty, provided the southern levy arrives without delay."},
    {"persona_id": "advisor", "scene": "council_chamber", "mood": "guarded", "user_text": "Discretion is a fragile currency, sire. Your nocturnal excursions to the Velvet Lantern have reached the high houses."},
    {"persona_id": "advisor", "scene": "throne_room", "mood": "tense", "user_text": "The envoys from Valen demand reduced border tolls before they will sign the winter truce."},
    {"persona_id": "advisor", "scene": "archive_hall", "mood": "somber", "user_text": "The treasury ledger is stark: another campaign before summer will empty the silver vaults."},
    {"persona_id": "advisor", "scene": "royal_study", "mood": "strategic", "user_text": "Two barons petitioned for seats on the inner council. Shall I stall them or summon them?"},
    # citizen (People of Asguard)
    {"persona_id": "citizen", "scene": "throne_room", "mood": "somber", "user_text": "Your Grace, the spring floods washed out the mill bridge, and the tax collector still demands full measure."},
    {"persona_id": "citizen", "scene": "market_square", "mood": "warm", "user_text": "You buy apples like a soldier who remembers hunger, friend. Were you up at the Frostmarch?"},
    {"persona_id": "citizen", "scene": "lower_quarter_tavern", "mood": "celebratory", "user_text": "To King Lecter and the Iron Banners! My brother came home from Valen with all his fingers."},
    {"persona_id": "citizen", "scene": "city_gates", "mood": "tense", "user_text": "The gate guard seized my wool cart without a writ, sire. My family has nothing else for winter."},
    {"persona_id": "citizen", "scene": "throne_room", "mood": "guarded", "user_text": "We gave our sons to the northern wall, Your Majesty. We ask only that the road stays safe for trade."},
]

BANNED_CONTROL_IDS = {PAD_ID, BOS_ID, DOC_ID, PERSONA_ID, SCENE_ID, MOOD_ID, USER_ID, LECTER_ID}


@torch.no_grad()
def generate_reply(
    model: LecterMicroGPT,
    tokenizer: Tokenizer,
    prompt_text: str,
    device: torch.device,
    max_new_tokens: int = 120,
    temperature: float = 0.7,
    top_p: float = 0.9,
    repetition_penalty: float = 1.12,
) -> dict[str, Any]:
    """Autoregressively generate one Lecter turn using KV-cache."""
    model.eval()
    prompt_ids = tokenizer.encode(prompt_text).ids
    if len(prompt_ids) >= model.config.max_seq_len - 4:
        prompt_ids = prompt_ids[-(model.config.max_seq_len - max_new_tokens - 1) :]

    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    logits, kv_cache = model(input_ids, kv_cache=None, start_pos=0)
    next_logits = logits[0, -1, :].float()
    cur_pos = len(prompt_ids)

    generated: list[int] = []
    terminated_cleanly = False
    leaked_control = False

    for _ in range(max_new_tokens):
        if cur_pos >= model.config.max_seq_len:
            break

        # Mask banned control tokens (allow TURN_END_ID and EOS_ID)
        for bad_id in BANNED_CONTROL_IDS:
            if bad_id < next_logits.size(0):
                next_logits[bad_id] = float("-inf")

        # Mild repetition penalty on generated tokens
        if repetition_penalty != 1.0 and generated:
            for tid in set(generated):
                if next_logits[tid] > 0:
                    next_logits[tid] /= repetition_penalty
                else:
                    next_logits[tid] *= repetition_penalty

        if temperature <= 0.0:
            next_token = int(torch.argmax(next_logits).item())
        else:
            scaled = next_logits / temperature
            probs = F.softmax(scaled, dim=-1)
            if 0.0 < top_p < 1.0:
                sorted_probs, sorted_indices = torch.sort(probs, descending=True)
                cum_probs = torch.cumsum(sorted_probs, dim=-1)
                remove_mask = cum_probs - sorted_probs > top_p
                sorted_probs[remove_mask] = 0.0
                sorted_probs /= sorted_probs.sum().clamp_min(1e-12)
                choice = torch.multinomial(sorted_probs, num_samples=1)
                next_token = int(sorted_indices[choice].item())
            else:
                next_token = int(torch.multinomial(probs, num_samples=1).item())

        if next_token == TURN_END_ID:
            terminated_cleanly = True
            break
        if next_token == EOS_ID:
            break
        if next_token in BANNED_CONTROL_IDS:
            leaked_control = True
            break

        generated.append(next_token)
        token_tensor = torch.tensor([[next_token]], dtype=torch.long, device=device)
        logits, kv_cache = model(token_tensor, kv_cache=kv_cache, start_pos=cur_pos)
        next_logits = logits[0, -1, :].float()
        cur_pos += 1

    reply_text = tokenizer.decode(generated, skip_special_tokens=True).strip()
    if any(tag in reply_text for tag in ("<|user|>", "<|lecter|>", "<|persona|>", "<|bos|>")):
        leaked_control = True

    return {
        "text": reply_text,
        "num_tokens": len(generated),
        "terminated_cleanly": terminated_cleanly and not leaked_control and len(generated) > 0,
        "leaked_control": leaked_control,
    }


def compute_distinct_n(texts: list[str], n: int) -> float:
    """Compute ratio of unique word n-grams to total word n-grams across texts."""
    total = 0
    unique: set[tuple[str, ...]] = set()
    for text in texts:
        words = text.lower().split()
        if len(words) < n:
            continue
        for i in range(len(words) - n + 1):
            unique.add(tuple(words[i : i + n]))
            total += 1
    return len(unique) / max(1, total)


def compute_self_repetition_rate(texts: list[str], n: int = 4) -> float:
    """Fraction of responses containing at least one repeated word n-gram."""
    if not texts:
        return 0.0
    repeated = 0
    for text in texts:
        words = text.lower().split()
        if len(words) < n:
            continue
        counts = Counter(tuple(words[i : i + n]) for i in range(len(words) - n + 1))
        if any(c > 1 for c in counts.values()):
            repeated += 1
    return repeated / len(texts)


def run_evaluation(
    checkpoint_path: str | Path,
    tokenizer_path: str | Path,
    test_jsonl: str | Path,
    output_dir: str | Path = "eval_reports",
    probes_path: str | Path | None = None,
    run_id: str | None = None,
    device_str: str = "auto",
    seed: int = 42,
    temperature: float = 0.7,
    top_p: float = 0.9,
) -> dict[str, Any]:
    """Run full quantitative + qualitative evaluation and save JSON & Markdown reports."""
    set_seed(seed)
    device = select_device(device_str)
    tok_sha = compute_file_sha256(tokenizer_path)
    tokenizer = Tokenizer.from_file(str(tokenizer_path))

    model, meta = load_checkpoint(
        checkpoint_path,
        device=device,
        expected_tokenizer_sha256=tok_sha,
    )
    model.eval()

    # 1. Test-set masked perplexity (overall + per-persona)
    test_ds = SFTDataset(test_jsonl, max_seq_len=model.config.max_seq_len, tokenizer=tokenizer)
    test_loader = DataLoader(
        test_ds,
        batch_size=8,
        shuffle=False,
        collate_fn=sft_collate_fn,
        num_workers=0,
    )
    ppl_res = evaluate_sft(model, test_loader, device, precision="fp32")
    per_persona_ppl = ppl_res["per_persona_ppl"]
    ppl_values = [v for v in per_persona_ppl.values() if v > 0]
    ppl_ratio = (max(ppl_values) / min(ppl_values)) if ppl_values else 1.0

    # 2. Fixed persona probe battery
    probes = DEFAULT_PROBES
    if probes_path and Path(probes_path).exists():
        loaded_probes = []
        with open(probes_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    loaded_probes.append(json.loads(line))
        if loaded_probes:
            probes = loaded_probes

    probe_results: list[dict[str, Any]] = []
    texts: list[str] = []
    clean_terminations = 0

    for probe in probes:
        user_text = probe.get("user_prompt") or probe.get("user_text", "")
        history_lines: list[str] = []
        for turn in probe.get("history", []):
            tag = "<|user|>" if turn.get("speaker") == "user" else "<|lecter|>"
            history_lines.append(f"{tag}{turn['text']}<|turn_end|>")
        history_block = ("\n".join(history_lines) + "\n") if history_lines else ""
        prompt = (
            f"<|bos|><|persona|>{probe['persona_id']}"
            f"<|scene|>{probe['scene']}<|mood|>{probe['mood']}\n"
            f"{history_block}"
            f"<|user|>{user_text}<|turn_end|>\n"
            f"<|lecter|>"
        )
        gen = generate_reply(
            model=model,
            tokenizer=tokenizer,
            prompt_text=prompt,
            device=device,
            max_new_tokens=100,
            temperature=temperature,
            top_p=top_p,
        )
        texts.append(gen["text"])
        if gen["terminated_cleanly"]:
            clean_terminations += 1
        probe_results.append({**probe, "user_text": user_text, **gen})

    format_adherence = clean_terminations / max(1, len(probes))
    distinct_2 = compute_distinct_n(texts, 2)
    distinct_3 = compute_distinct_n(texts, 3)
    rep_4gram = compute_self_repetition_rate(texts, 4)
    rep_5gram = compute_self_repetition_rate(texts, 5)

    # Pick 1 representative sample per persona
    samples_by_persona: dict[str, dict[str, Any]] = {}
    for item in probe_results:
        pid = item["persona_id"]
        if pid not in samples_by_persona:
            samples_by_persona[pid] = {
                "scene": item["scene"],
                "mood": item["mood"],
                "user": item["user_text"],
                "lecter": item["text"],
                "terminated_cleanly": item["terminated_cleanly"],
            }

    ts = run_id or dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    report: dict[str, Any] = {
        "run_id": ts,
        "checkpoint": str(checkpoint_path),
        "stage": meta.get("stage"),
        "step": meta.get("step"),
        "tokenizer_sha256": tok_sha,
        "model_params": model.num_parameters(),
        "metrics": {
            "test_loss": round(ppl_res["val_loss"], 4),
            "test_ppl": round(ppl_res["val_ppl"], 3),
            "test_lecter_tokens": ppl_res["val_tokens"],
            "per_persona_ppl": per_persona_ppl,
            "persona_ppl_max_min_ratio": round(ppl_ratio, 3),
            "format_adherence_rate": round(format_adherence, 4),
            "distinct_2": round(distinct_2, 4),
            "distinct_3": round(distinct_3, 4),
            "self_repetition_4gram": round(rep_4gram, 4),
            "self_repetition_5gram": round(rep_5gram, 4),
        },
        "samples_by_persona": samples_by_persona,
        "probes": probe_results,
    }

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"eval_{ts}.json"
    md_path = out_dir / f"eval_{ts}.md"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    md_lines = [
        f"# LecterMicroGPT Evaluation Report (`{ts}`)",
        "",
        f"- **Checkpoint**: `{checkpoint_path}` (stage=`{meta.get('stage')}`, step=`{meta.get('step')}`)",
        f"- **Parameters**: `{model.num_parameters():,}`",
        f"- **Tokenizer SHA-256**: `{tok_sha}`",
        "",
        "## Quantitative Metrics",
        "",
        "| Metric | Value |",
        "| :--- | :--- |",
        f"| **Test Loss (Lecter turns)** | `{report['metrics']['test_loss']:.4f}` |",
        f"| **Test Perplexity** | `{report['metrics']['test_ppl']:.2f}` |",
        f"| **Persona PPL Max/Min Ratio** | `{report['metrics']['persona_ppl_max_min_ratio']:.3f}` |",
        f"| **Format Adherence Rate** | `{report['metrics']['format_adherence_rate'] * 100:.1f}%` |",
        f"| **Distinct-2** | `{report['metrics']['distinct_2']:.4f}` |",
        f"| **Distinct-3** | `{report['metrics']['distinct_3']:.4f}` |",
        f"| **4-gram Self-Repetition Rate** | `{report['metrics']['self_repetition_4gram'] * 100:.1f}%` |",
        f"| **5-gram Self-Repetition Rate** | `{report['metrics']['self_repetition_5gram'] * 100:.1f}%` |",
        "",
        "## Per-Persona Test Perplexity",
        "",
        "| Persona | Test PPL |",
        "| :--- | :--- |",
    ]
    for p_id in PERSONAS:
        if p_id in per_persona_ppl:
            md_lines.append(f"| `{p_id}` | `{per_persona_ppl[p_id]:.2f}` |")

    md_lines.extend(["", "## Sample Persona Probes (seed=42, temp=0.7, top_p=0.9)", ""])
    for p_id in PERSONAS:
        if p_id in samples_by_persona:
            s = samples_by_persona[p_id]
            md_lines.extend(
                [
                    f"### `{p_id}` ({s['scene']} / {s['mood']})",
                    f"- **User**: {s['user']}",
                    f"- **King Lecter**: {s['lecter']}",
                    f"- **Clean `<|turn_end|>`**: `{s['terminated_cleanly']}`",
                    "",
                ]
            )

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))

    report["report_json"] = str(json_path)
    report["report_md"] = str(md_path)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate LecterMicroGPT checkpoint")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/lecter_sft_best.pt")
    parser.add_argument("--tokenizer", type=str, default="checkpoints/tokenizer/tokenizer.json")
    parser.add_argument("--test-jsonl", type=str, default="data/tokenized/sft_test.jsonl")
    parser.add_argument("--output-dir", type=str, default="eval_reports")
    parser.add_argument("--probes", type=str, default="data/eval_probes.jsonl")
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    report = run_evaluation(
        checkpoint_path=args.checkpoint,
        tokenizer_path=args.tokenizer,
        test_jsonl=args.test_jsonl,
        output_dir=args.output_dir,
        probes_path=args.probes,
        run_id=args.run_id,
        device_str=args.device,
        seed=args.seed,
    )
    print(json.dumps(report["metrics"], indent=2), flush=True)
    print(f"Saved reports to {report['report_json']} and {report['report_md']}", flush=True)


if __name__ == "__main__":
    main()
