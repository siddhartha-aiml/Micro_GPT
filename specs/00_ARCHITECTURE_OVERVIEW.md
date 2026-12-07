# 00 — System Architecture Overview: Lecter Micro-GPT

## 1. Objective

Build an end-to-end, from-scratch **Transformer Micro-GPT** system centered on a fictional character, **King Lecter of Asguard**—a warrior-monarch balancing military campaigns, royal governance, and passionate private life. The system comprises:

1. **Part 1 — Domain Dataset & World Corpus**: A structured dataset modeling Lecter's world, lore, and multi-turn interpersonal dialogues across six distinct relationship personas (Wife, Mistress, Courtesans/Sex Workers, Army Chief, Royal Advisor, and Citizens of Asguard).
2. **Part 2 — Custom Tokenizer & Micro-GPT Neural Network**: A domain-specific Byte-Pair Encoding (BPE) tokenizer and a decoder-only Transformer implemented from scratch in PyTorch.
3. **Part 3 — Two-Stage Training & Evaluation Pipeline**: Base causal language modeling (pretraining) followed by dialogue-masked Supervised Fine-Tuning (SFT), with automated quantitative and persona-consistency evaluation.
4. **Part 4 — Custom Chat Harness**: A standalone inference engine with KV-caching, configurable decoding, persona/scene state management, sliding-window context management, session persistence, and CLI + local HTTP/SSE interfaces.

---

## 2. System Architecture

```mermaid
flowchart TD
    subgraph P1["Part 1: Data & World Pipeline"]
        CB["Character Bible & Lore Seeds"] --> GEN["Corpus Generator & Curated Templates"]
        GEN --> VAL["Schema, Deduplication & Quality Validators"]
        VAL --> CA["Corpus A: Narrative & Lore (.jsonl)"]
        VAL --> CB2["Corpus B: Persona Dialogues (.jsonl)"]
    end

    subgraph P2["Part 2: Tokenizer & Model"]
        CA --> TOK["Custom BPE Tokenizer (vocab 4096–8192)"]
        CB2 --> TOK
        TOK --> BIN["Packed Token Datasets (.bin)"]
        BIN --> MODEL["Micro-GPT Transformer (PyTorch, From Scratch)"]
    end

    subgraph P3["Part 3: Training & Evaluation"]
        MODEL --> PT["Stage 1: Causal LM Pretraining"]
        PT --> SFT["Stage 2: Assistant-Masked Dialogue SFT"]
        SFT --> EVAL["Automated Metrics & Persona Eval Suite"]
        EVAL --> CKPT["Exported Inference Checkpoint (.pt / .safetensors)"]
    end

    subgraph P4["Part 4: Custom Chat Harness"]
        CKPT --> ENG["Inference Engine (KV-Cache + Samplers)"]
        ENG --> CTX["Persona, Scene & Context Window Manager"]
        CTX --> CLI["Interactive CLI Harness"]
        CTX --> API["Local HTTP / SSE API Server"]
        CTX --> STORE["Session Store (JSON / SQLite)"]
    end
```

---

## 3. Specification Index

| Spec Document | Scope | Key Deliverables |
| :--- | :--- | :--- |
| [00_ARCHITECTURE_OVERVIEW.md](./00_ARCHITECTURE_OVERVIEW.md) | Master overview | Architecture, directory layout, hardware tiers, milestones |
| [01_DATASET_SPEC.md](./01_DATASET_SPEC.md) | Part 1: Dataset | Character bible, 6 persona profiles, JSONL schemas, generation & QA pipeline |
| [02_TOKENIZER_AND_MODEL_SPEC.md](./02_TOKENIZER_AND_MODEL_SPEC.md) | Part 2: Model | BPE tokenizer spec, special tokens, Micro-GPT architecture, size tiers, KV-cache |
| [03_TRAINING_AND_EVAL_SPEC.md](./03_TRAINING_AND_EVAL_SPEC.md) | Part 3: Training | Pretraining + SFT masking, optimizer/scheduler, overfitting controls, eval rubric |
| [04_CHAT_HARNESS_SPEC.md](./04_CHAT_HARNESS_SPEC.md) | Part 4: Harness | Sampling pipeline, prompt assembly, context budgeting, CLI commands, HTTP SSE API |

---

## 4. Target Project Directory Layout

```text
Micro_GPT/
├── specs/                          # Technical specifications (this directory)
├── configs/
│   ├── model_tiny.yaml             # ~3M params (fast smoke test)
│   ├── model_small.yaml            # ~14M params (primary recommended target)
│   ├── model_medium.yaml           # ~45M params (scaled corpus target)
│   ├── train_pretrain.yaml
│   └── train_sft.yaml
├── data/
│   ├── raw/                        # Lore seeds, character bible, raw generations
│   ├── processed/                  # Validated, deduplicated JSONL splits
│   │   ├── corpus_a_train.jsonl
│   │   ├── corpus_a_val.jsonl
│   │   ├── corpus_b_train.jsonl
│   │   ├── corpus_b_val.jsonl
│   │   └── corpus_b_test.jsonl
│   └── tokenized/                  # Memory-mapped uint16 token arrays (.bin)
├── src/
│   ├── data_pipeline/
│   │   ├── schema.py               # Pydantic schemas for Corpus A & B
│   │   ├── generator.py            # Prompted synthetic & template expansion
│   │   ├── validator.py            # Dedup, token stats, persona balance checks
│   │   └── pack.py                 # Tokenization & binary sequence packing
│   ├── tokenizer/
│   │   ├── train_bpe.py            # Custom BPE training script
│   │   └── wrapper.py              # Encode/decode + special token utilities
│   ├── model/
│   │   ├── config.py               # ModelConfig dataclass
│   │   ├── layers.py               # RMSNorm, RoPE, SwiGLU, CausalSelfAttention
│   │   ├── gpt.py                  # LecterMicroGPT + KV-cache forward pass
│   │   └── checkpoint.py           # Save/load weights + config + tokenizer hash
│   ├── training/
│   │   ├── dataset.py              # Pretrain memmap dataset & SFT masked dataset
│   │   ├── pretrain.py             # Stage 1 trainer
│   │   ├── sft.py                  # Stage 2 trainer (assistant-only loss)
│   │   └── evaluate.py             # Perplexity, diversity, persona probe eval
│   └── harness/
│       ├── sampler.py              # Temp, top-k, top-p, min-p, rep penalty
│       ├── engine.py               # Autoregressive streaming generator w/ KV-cache
│       ├── context.py              # Persona/scene state & token budget manager
│       ├── storage.py              # Session persistence (SQLite/JSON)
│       ├── cli.py                  # Interactive terminal chatbot
│       └── server.py               # Local FastAPI/SSE server
├── checkpoints/                    # Saved model checkpoints & tokenizer artifacts
├── eval_reports/                   # JSON & Markdown evaluation runs
└── tests/                          # Unit & integration tests
```

---

## 5. Hardware & Scale Feasibility Matrix

Training a Transformer **from scratch** requires matching model size to dataset token count (roughly 15–30 tokens per parameter for fluent domain-specific convergence without severe overfitting).

| Tier | Parameters | Target Corpus Size | Context Length | Target Hardware | Est. Pretrain Time |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Tiny (Debug)** | ~3.2M | 2M–5M tokens | 512 | CPU / Apple Silicon MPS | 10–25 min (MPS) |
| **Small (Primary)** | ~14.5M | 15M–40M tokens | 512–1024 | Apple Silicon MPS (16GB+) or Single GPU (RTX 3060/4060+) | 1.5–4 hrs (MPS) / 20–45 min (GPU) |
| **Medium (Stretch)** | ~45M | 60M–150M tokens | 1024 | Single GPU (16GB–24GB VRAM) | 3–8 hrs (GPU) |

> **Key Engineering Principle**: A 14M-parameter model trained cleanly on 20M–30M high-diversity domain tokens with a dedicated 6,144-token vocabulary will significantly outperform a larger under-trained model that overfits or collapses into repetitive phrases.

---

## 6. Implementation Milestones

| Phase | Milestone | Exit Criteria |
| :--- | :--- | :--- |
| **Phase 1** | Dataset & Tokenizer | Validated Corpus A + Corpus B splits; balanced across all 6 personas; BPE tokenizer trained with `< 0.5%` UNK/byte-fallback rate and verified round-trip encoding. |
| **Phase 2** | Micro-GPT Implementation | Unit tests pass for RoPE, causal masking, KV-cache equivalence (`max_diff < 1e-5` vs. full forward pass), and overfitting a single batch to `< 0.05` loss. |
| **Phase 3** | Pretraining & SFT | Stage 1 validation perplexity plateaus cleanly; Stage 2 SFT produces coherent, persona-conditioned responses with `< 5%` format violations. |
| **Phase 4** | Custom Chat Harness | Interactive CLI and HTTP SSE server stream tokens at `> 30 tok/s` on local hardware; persona/scene switching and session save/load verified. |
| **Phase 5** | Evaluation & Iteration | Automated eval report generated across all 6 personas; human review of 30+ test prompts confirms distinct voices and relationship awareness. |
