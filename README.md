# Micro_GPT — King Lecter of Asguard

A from-scratch **Transformer Micro-GPT** trained on the fictional world and private life scenarios of **King Lecter of Asguard**, complete with a custom Byte-Level BPE tokenizer, two-stage training pipeline (Causal LM pretraining + assistant-masked dialogue SFT), a custom KV-cached chat harness (interactive CLI + FastAPI/SSE server), and a ready-to-run **Podman** local deployment.

## Architecture & Specifications

All architecture, dataset, model, training, and chat harness specifications live in [`specs/`](./specs):

- **[00_ARCHITECTURE_OVERVIEW.md](./specs/00_ARCHITECTURE_OVERVIEW.md)** — End-to-end architecture, directory structure, hardware tiers, and implementation milestones.
- **[01_DATASET_SPEC.md](./specs/01_DATASET_SPEC.md)** — Character bible for King Lecter, 6 interlocutor personas (`wife`, `mistress`, `courtesan`, `army_chief`, `advisor`, `citizen`), dual-corpus strategy, JSONL schemas, and QA validation pipeline.
- **[02_TOKENIZER_AND_MODEL_SPEC.md](./specs/02_TOKENIZER_AND_MODEL_SPEC.md)** — Custom BPE tokenizer, fixed special tokens (`0..15`), PyTorch Micro-GPT architecture (Pre-RMSNorm, RoPE, SwiGLU, Causal SDPA, weight tying, KV-cache), and model size tiers.
- **[03_TRAINING_AND_EVAL_SPEC.md](./specs/03_TRAINING_AND_EVAL_SPEC.md)** — Stage 1 pretraining, Stage 2 assistant-only masked SFT, hyperparameters, MPS/CUDA/CPU portability, and quantitative + persona evaluation rubrics.
- **[04_CHAT_HARNESS_SPEC.md](./specs/04_CHAT_HARNESS_SPEC.md)** — Custom inference engine, sampling pipeline, sliding-window context manager, SQLite/JSON session persistence, interactive CLI, and local FastAPI/SSE server.

---

## Quick Start (Local Python)

### 1. Environment Setup

```bash
cd Micro_GPT
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Interactive CLI Chatbot

Launch the Rich interactive terminal chatbot with live token streaming:

```bash
source .venv/bin/activate
python lecter_cli.py --persona wife --scene royal_chambers --mood warm
```

Available personas: `wife`, `mistress`, `courtesan`, `army_chief`, `advisor`, `citizen`.

Inside the CLI, use slash commands to steer the scene live:

| Command | Description |
| :--- | :--- |
| `/persona <id>` | Switch active interlocutor (`wife`, `mistress`, `courtesan`, `army_chief`, `advisor`, `citizen`) |
| `/scene <name>` | Change active setting (`royal_chambers`, `war_tent`, `throne_room`, `velvet_lantern_parlor`, etc.) |
| `/mood <name>` | Change emotional tone (`warm`, `tense`, `playful`, `strategic`, `somber`, `celebratory`) |
| `/params [key=val ...]` | Inspect or update live sampling parameters (`temp`, `top_k`, `top_p`, `min_p`, `rep`) |
| `/status` | Display active persona, scene, mood, token usage, and decode speed |
| `/undo` / `/regen` | Undo last turn or regenerate Lecter's last response |
| `/save [name]` / `/load <id>` | Persist or resume a conversation session |
| `/reset` | Clear conversation history while keeping persona/scene/mood |
| `/quit` | Save state and exit |

Single-turn non-interactive CLI test:

```bash
python lecter_cli.py --persona army_chief --scene war_tent --mood strategic \
  --once "The northern scouts report movement at the pass, Your Majesty."
```

### 3. Local FastAPI / SSE Server

```bash
source .venv/bin/activate
uvicorn src.harness.server:app --host 0.0.0.0 --port 8000
```

---

## Podman Local Deployment

The project ships with a lean CPU-PyTorch `Containerfile`, `compose.yaml` (`lecter-api` + `lecter-cli` profile), and helper scripts under `scripts/`.

### Prerequisites (macOS)

```bash
podman --version
podman machine list
# If podman-machine-default is stopped:
podman machine start
```

### 1. Build & Deploy the Web UI & API Server

```bash
./scripts/deploy_podman.sh
```

This builds `localhost/lecter-micro-gpt:latest` (`lecter-api`) and `localhost/lecter-micro-gpt-ui:latest` (`lecter-ui`), starts:
- **React + TypeScript Web UI** at `http://127.0.0.1:3008` (streaming Chat Chamber + full Model Card & Weights Inspector, configurable via `LECTER_UI_PORT=3008`, proxying `/api/` -> `lecter-api:8000` with unbuffered SSE).
- **FastAPI / SSE API Server** at `http://127.0.0.1:8008` (mapping host port `${LECTER_PORT:-8008}` to container port `8000`, with a persistent volume `lecter_data` for `sessions.db`). Set `LECTER_PORT=8000` if port `8000` is free on your host.

### 2. Verify Health, Model Card & Chat via HTTP API

```bash
# Check health & full Model Card (architecture, weights, eval metrics)
curl -s http://127.0.0.1:8008/health | python3 -m json.tool
curl -s http://127.0.0.1:8008/model-card | python3 -m json.tool
# Also accessible through the UI proxy:
curl -s http://127.0.0.1:3008/api/health | python3 -m json.tool

# Create a session
SESSION_ID=$(curl -s -X POST http://127.0.0.1:8008/sessions \
  -H "Content-Type: application/json" \
  -d '{"persona_id":"wife","scene":"royal_chambers","mood":"warm"}' \
  | python3 -c "import sys,json; print(json.load(sys.stdin)['session_id'])")

# Non-streaming chat
curl -s -X POST "http://127.0.0.1:8008/sessions/${SESSION_ID}/chat" \
  -H "Content-Type: application/json" \
  -d '{"message":"You return late from the war council, my lord.","stream":false}' \
  | python3 -m json.tool

# Streaming chat (Server-Sent Events)
curl -N -X POST "http://127.0.0.1:8008/sessions/${SESSION_ID}/chat" \
  -H "Content-Type: application/json" \
  -d '{"message":"Tell me what weighs on your mind tonight.","stream":true}'
```

### 3. Launch the Interactive CLI Inside Podman

```bash
./scripts/run_cli_podman.sh --persona wife --scene royal_chambers --mood warm
```

Or run a single-turn non-interactive test inside Podman:

```bash
./scripts/run_cli_podman.sh --persona army_chief --scene war_tent --mood strategic \
  --once "The northern scouts report movement at the pass, Your Majesty."
```

You can also invoke Podman Compose directly:

```bash
podman compose run --rm lecter-cli --persona courtesan --scene velvet_lantern_parlor --mood playful
```

### 4. Logs & Teardown

```bash
podman ps
podman logs -f lecter-api
podman compose down
```

---

## Rebuilding Data, Tokenizer, Training & Tests

```bash
source .venv/bin/activate

# Run full test suite
pytest -v

# Regenerate dataset, train tokenizer, and pack binary datasets
python -m src.data_pipeline.generator
python -m src.data_pipeline.validator
python -m src.tokenizer.train_bpe
python -m src.data_pipeline.pack

# Stage 1 pretraining + Stage 2 SFT + Evaluation
python -m src.training.pretrain --config configs/train_pretrain.yaml --model-config configs/model_tiny.yaml
python -m src.training.sft --config configs/train_sft.yaml --model-config configs/model_tiny.yaml
python -m src.training.evaluate --checkpoint checkpoints/lecter_sft_best.pt
```
