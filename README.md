# Micro_GPT — King Lecter of Asguard

A from-scratch **Transformer Micro-GPT** trained on the fictional world and private life scenarios of **King Lecter of Asguard**, complete with a custom Byte-Level BPE tokenizer, two-stage training pipeline (Causal LM pretraining + assistant-masked dialogue SFT), and a custom chat harness with KV-caching and persona/scene state management.

## Technical Specifications

All architecture, dataset, model, training, and chat harness specifications live in [`specs/`](./specs):

- **[00_ARCHITECTURE_OVERVIEW.md](./specs/00_ARCHITECTURE_OVERVIEW.md)** — End-to-end architecture, directory structure, hardware tiers, and implementation milestones.
- **[01_DATASET_SPEC.md](./specs/01_DATASET_SPEC.md)** — Part 1: Character bible for King Lecter, 6 interlocutor personas (`wife`, `mistress`, `courtesan`, `army_chief`, `advisor`, `citizen`), dual-corpus strategy, JSONL schemas, and QA validation pipeline.
- **[02_TOKENIZER_AND_MODEL_SPEC.md](./specs/02_TOKENIZER_AND_MODEL_SPEC.md)** — Custom BPE tokenizer, fixed special tokens, PyTorch Micro-GPT architecture (Pre-RMSNorm, RoPE, SwiGLU, Causal SDPA, weight tying, KV-cache), and model size tiers.
- **[03_TRAINING_AND_EVAL_SPEC.md](./specs/03_TRAINING_AND_EVAL_SPEC.md)** — Stage 1 pretraining, Stage 2 assistant-only masked SFT, hyperparameters, MPS/CUDA portability, and quantitative + persona evaluation rubrics.
- **[04_CHAT_HARNESS_SPEC.md](./specs/04_CHAT_HARNESS_SPEC.md)** — Custom inference engine, sampling pipeline, sliding-window context manager, SQLite/JSON session persistence, interactive CLI, and local FastAPI/SSE server.
