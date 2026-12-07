# 03 — Training & Evaluation Specification

## 1. Two-Stage Training Protocol

Training proceeds in two distinct stages to separate **language & world fluency** from **conversational turn-taking as King Lecter**.

### Stage 1: Base Causal LM Pretraining (`src/training/pretrain.py`)
- **Data**: `corpus_a_train` (Lore & Chronicles) + `corpus_b_train` (serialized dialogues), shuffled at the document/conversation level and packed into contiguous `uint16` binary streams (`.bin`) separated by `<|eos|>`.
- **Sequence Packing**: Fixed chunks of `max_seq_len` (`512` or `1024`) tokens sampled via memory-mapped `np.memmap`.
- **Objective**: Standard next-token cross-entropy loss across **all** non-pad tokens:
  $$\mathcal{L}_{\text{PT}} = -\frac{1}{N} \sum_{t=1}^{N} \log P_\theta(x_{t+1} \mid x_{\le t})$$
- **Goal**: Learn English syntax, Asguard world lore, character names, and general speaking cadence.

### Stage 2: Assistant-Masked Dialogue SFT (`src/training/sft.py`)
- **Initialization**: Load best Stage 1 checkpoint (lowest `val_loss`).
- **Data**: `corpus_b_train` only (structured multi-turn persona dialogues).
- **Loss Masking (Critical)**:
  - Compute cross-entropy loss **only** on tokens inside King Lecter's turns (from the token immediately after `<|lecter|>` through and including `<|turn_end|>`).
  - All header tokens (`<|bos|>`, `<|persona|>...`, `<|scene|>...`, `<|mood|>...`) and all interlocutor turns (`<|user|>...<|turn_end|>`) are masked with `label = -100` (`ignore_index=-100`).
  - **Why**: Prevents the model from wasting capacity predicting user inputs and enforces crisp turn termination at `<|turn_end|>`.
- **Goal**: Sharpen persona conditioning across all 6 interlocutors (`wife`, `mistress`, `courtesan`, `army_chief`, `advisor`, `citizen`) and stop cleanly at turn boundaries.

---

## 2. Hyperparameters & Optimization

### 2.1 Optimizer & Precision
- **Optimizer**: `torch.optim.AdamW`
  - `betas = (0.9, 0.95)`, `eps = 1e-8`
  - **Decoupled Parameter Groups**:
    - Group A (`weight_decay = 0.1`): All 2D+ weight matrices (`Linear`, `Embedding`).
    - Group B (`weight_decay = 0.0`): All 1D tensors (`RMSNorm` scales, any biases).
- **Gradient Clipping**: Global L2 norm clipped at `1.0`.
- **Mixed Precision**:
  - CUDA (Ampere+): `torch.bfloat16` autocast (no GradScaler needed).
  - Apple Silicon (MPS): `torch.float16` or `bfloat16` autocast (PyTorch 2.4+ supports MPS `bf16`; fallback to `fp32` if instability occurs).
  - CPU: `float32` (or `bfloat16` on supported CPUs).

### 2.2 Stage-by-Stage Training Schedule (`Small` ~16.5M Tier)

| Parameter | Stage 1: Pretraining | Stage 2: Dialogue SFT |
| :--- | :---: | :---: |
| **Effective Batch Size (Tokens)** | 32,768 tokens (e.g., `B=16, T=512, grad_accum=4`) | 16,384 tokens (e.g., `B=8, T=512, grad_accum=4`) |
| **Peak Learning Rate** | `6e-4` | `1.5e-4` |
| **Min Learning Rate** | `6e-5` (10% of peak) | `1.5e-5` |
| **LR Schedule** | Linear warmup (5% steps) → Cosine decay | Linear warmup (10% steps) → Cosine decay |
| **Epochs / Token Budget** | 2–4 epochs (~60M–100M token exposures) | 2–3 epochs (early stop on `val_sft_loss`) |
| **Dropout** | `0.10` | `0.15` (higher to curb SFT memorization) |
| **Label Smoothing** | `0.0` | `0.05` (optional, reduces overconfident loops) |
| **Eval & Checkpoint Interval** | Every 250 optimizer steps | Every 100 optimizer steps |

---

## 3. Overfitting & Degeneration Controls

Because a Micro-GPT trained from scratch on a custom dataset has a smaller corpus than web-scale LLMs, monitor these failure modes explicitly:

1. **Train/Val Divergence**: Stop Stage 2 immediately if `val_sft_loss` rises for 3 consecutive evaluation intervals while `train_sft_loss` drops. Always keep `best.pt` (lowest validation loss) separately from `latest.pt`.
2. **Repetition Collapse**: Track 4-gram repetition rate during periodic sample probes; if it exceeds `10%`, increase dropout (`0.15`), add more diverse synthetic dialogues, or lower epochs.
3. **Persona Collapse**: Log validation perplexity **per persona** (`val_ppl_wife`, `val_ppl_mistress`, `val_ppl_courtesan`, `val_ppl_army_chief`, `val_ppl_advisor`, `val_ppl_citizen`). If any persona lags by `> 20%` perplexity, upsample or enrich that persona's training split.

---

## 4. Checkpoint Format (`src/model/checkpoint.py`)

Every saved checkpoint (`.pt` or `.safetensors` + `.json`) must be self-describing:

```json
{
  "model_state_dict": "...",
  "optimizer_state_dict": "... (omitted in inference export)",
  "model_config": { "vocab_size": 6144, "n_layers": 8, "d_model": 384, "..." : "..." },
  "tokenizer_sha256": "e3b0c442...",
  "stage": "pretrain | sft",
  "step": 4500,
  "metrics": { "val_loss": 2.41, "val_ppl": 11.13 }
}
```

---

## 5. Evaluation Suite (`src/training/evaluate.py`)

Run automatically at the end of Stage 1 and Stage 2, writing a structured report to `eval_reports/eval_<run_id>.json` and `.md`.

### 5.1 Quantitative Metrics (Computed on `corpus_b_test.jsonl`)

| Metric | Definition | Target Threshold (`Small`) |
| :--- | :--- | :---: |
| **Overall Test Perplexity** | $\exp(\mathcal{L}_{\text{SFT}})$ on masked Lecter turns | `< 15.0` (domain-specific vocab) |
| **Per-Persona Perplexity** | Test PPL broken down by all 6 `persona_id` values | Max/Min ratio `< 1.35` |
| **Format Adherence Rate** | `%` of generations that terminate cleanly on `<\|turn_end\|>` without emitting `<\|user\|>` or broken tags | `>= 97%` |
| **Distinct-2 / Distinct-3** | Ratio of unique bigrams/trigrams across 120 sampled responses | `Distinct-2 >= 0.65` |
| **Self-Repetition Rate** | `%` of responses containing any repeated 5-gram within the same turn | `< 3%` |

### 5.2 Fixed Persona Probe Battery (30 Prompts = 5 per Persona)

Maintain a locked `data/eval_probes.jsonl` file containing 5 fixed scenarios per persona (including multi-turn history probes). Every checkpoint generates responses with a fixed seed (`seed=42`, `temp=0.7`, `top_p=0.9`) for side-by-side human inspection on a 1–5 rubric:

1. **In-Character Voice**: Sounds like King Lecter (grounded, commanding/passionate, no modern AI phrasing).
2. **Persona Differentiation**: Clearly adapts register to Wife vs. Mistress vs. Courtesan vs. Army Chief vs. Advisor vs. Citizen.
3. **Contextual Continuity**: References prior turns and the active `scene`/`mood` accurately.
4. **Coherence & Grammar**: Natural prose without drift, looping, or abrupt truncation.
