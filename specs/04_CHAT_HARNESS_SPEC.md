# 04 — Custom Chat Harness & Inference Runtime Specification

## 1. Purpose

Build a standalone, zero-bloat **custom chat harness** around the trained `LecterMicroGPT` checkpoint. Because a Micro-GPT has a compact context window (`512`–`1024` tokens) and is sensitive to decoding parameters, the harness is responsible for:
1. Fast KV-cached autoregressive token streaming.
2. Disciplined sampling & repetition-loop prevention.
3. Exact prompt serialization matching the SFT training contract.
4. Persona, scene, and mood state management + sliding-window context budgeting.
5. Session persistence and dual interfaces (interactive CLI + local HTTP/SSE API).

---

## 2. Inference Engine & Sampling Pipeline

### 2.1 Generation Loop (`src/harness/engine.py`)
1. **Prefill Phase**: Encode the assembled prompt into `input_ids: (1, T_prompt)`. Run one forward pass to populate `kv_cache` and obtain logits for the final position.
2. **Decode Phase**: For `step = 0 .. max_new_tokens - 1`:
   - Apply sampling transforms to logits.
   - Sample `next_token_id`.
   - Check stop conditions: `next_token_id in {ID(<|turn_end|>), ID(<|eos|>), ID(<|user|>)}`.
   - Decode incremental UTF-8 text chunk (handling multi-byte BPE tokens cleanly via incremental buffer) and `yield` to the caller.
   - Run single-token forward pass `(1, 1)` with `kv_cache` and `start_pos = T_prompt + step`.
   - If total sequence length reaches `max_seq_len`, halt cleanly.

### 2.2 Sampling Pipeline (`src/harness/sampler.py`)

Transforms are applied strictly in this order:

| Step | Parameter | Default | Role |
| :--- | :--- | :---: | :--- |
| 1. **Repetition Penalty** | `repetition_penalty` | `1.12` | Penalizes tokens already present in the last `64` tokens (CTRL-style divide/multiply) |
| 2. **Temperature Scaling** | `temperature` | `0.75` | `logits = logits / max(temp, 1e-5)`; `0.0` triggers greedy `argmax` |
| 3. **Top-K Filtering** | `top_k` | `40` | Zeroes out all logits outside top `k` |
| 4. **Min-P Filtering** | `min_p` | `0.05` | Drops tokens with prob `< min_p * max_prob` (especially effective for small models) |
| 5. **Top-P (Nucleus)** | `top_p` | `0.90` | Keeps smallest set of tokens whose cumulative softmax prob `>= top_p` |
| 6. **Multinomial Sample** | `seed` (optional) | `None` | Deterministic when `seed` is set for reproducible debugging |

### 2.3 Guardrail & Degeneration Hooks (Pre/Post-Generation)
- **N-Gram Loop Breaker**: During decoding, if the same 4-gram appears `>= 3` times in the current response, terminate early and trim back to the last complete sentence boundary (`.`, `?`, `!`).
- **Role-Leak Guard**: Hard-stop immediately if the model emits `<|user|>`, `<|persona|>`, or `<|bos|>` so Lecter never hallucinates the user's next turn.
- **Pluggable Policy Hook**: Provide `pre_hook(user_text, state)` and `post_hook(response_text, state)` interfaces so custom content or logging rules can be attached without modifying engine internals.

---

## 3. Context Window & State Manager (`src/harness/context.py`)

### 3.1 Conversation State Object
```python
@dataclass
class ChatSession:
    session_id: str
    persona_id: str           # wife | mistress | courtesan | army_chief | advisor | citizen
    scene: str                # e.g., royal_chambers, war_tent, velvet_lantern_parlor
    mood: str                 # e.g., tense, warm, playful, strategic
    history: list[Turn]       # [{"speaker": "user"|"lecter", "text": "...", "ts": ...}]
    created_at: str
    updated_at: str
```

### 3.2 Token Budgeting Algorithm (Sliding Window)
Given `max_seq_len` (e.g., `512`) and `reserve_gen_tokens` (e.g., `128`):
1. `prompt_budget = max_seq_len - reserve_gen_tokens` (e.g., `384` tokens).
2. Always pin the **State Header** at the front:
   `<|bos|><|persona|>{persona_id}<|scene|>{scene}<|mood|>{mood}\n`
3. Always include the **newest user turn** + trailing `<|lecter|>` cue:
   `<|user|>{latest_user_text}<|turn_end|>\n<|lecter|>`
4. Walk backward through `history` in complete `(user, lecter)` turn pairs, prepending pairs while `total_tokens <= prompt_budget`. Drop oldest pairs cleanly at turn boundaries (never slice mid-sentence).

---

## 4. Session Persistence (`src/harness/storage.py`)

- Store sessions in a lightweight local **SQLite** database (`data/sessions.db`) or per-session JSON files (`data/sessions/<session_id>.json`).
- Required operations: `create_session`, `append_turn`, `update_state(persona/scene/mood)`, `list_sessions`, `load_session`, `branch_session` (fork conversation from turn `k` for experimenting with different personas or moods).

---

## 5. User Interfaces

### 5.1 Interactive CLI Harness (`src/harness/cli.py`)
Launch via `python -m src.harness.cli --checkpoint checkpoints/sft_best.pt`.

Supports live token streaming and built-in slash commands:

| Command | Behavior |
| :--- | :--- |
| `/persona <id>` | Switch active interlocutor (`wife`, `mistress`, `courtesan`, `army_chief`, `advisor`, `citizen`) |
| `/scene <name>` | Change active setting (`war_tent`, `royal_chambers`, `throne_room`, `velvet_lantern_parlor`, etc.) |
| `/mood <name>` | Change emotional tone (`warm`, `tense`, `playful`, `strategic`, `somber`, `celebratory`) |
| `/params [temp=0.75] [top_p=0.9] [min_p=0.05] [rep=1.12]` | Inspect or update live sampling parameters |
| `/status` | Display active persona, scene, mood, token count, and tokens/sec of last turn |
| `/reset` | Clear conversation history while keeping current persona/scene |
| `/save [name]` / `/load <id>` | Persist or resume a conversation session |
| `/quit` | Save state and exit |

### 5.2 Local HTTP / SSE API Server (`src/harness/server.py`)
Lightweight FastAPI server (bind `127.0.0.1:8000` by default) so any web frontend can talk to Lecter:

| Endpoint | Method | Description |
| :--- | :---: | :--- |
| `/health` | `GET` | Returns model config, checkpoint metadata, device (`mps`/`cuda`/`cpu`) |
| `/sessions` | `POST` | Create a new session with `{persona_id, scene, mood}` |
| `/sessions/{id}` | `GET` / `PATCH` | Fetch history or update `{persona_id, scene, mood}` |
| `/sessions/{id}/chat` | `POST` | Send `{"message": "...", "stream": true, "sampling": {...}}`; returns Server-Sent Events (`text/event-stream`) token stream or JSON response |

---

## 6. Performance & Reliability Targets

| Metric | Target |
| :--- | :--- |
| **Time to First Token (TTFT)** | `< 80 ms` on Apple Silicon MPS / GPU (`Small` 16.5M tier, `T_prompt <= 384`) |
| **Decode Throughput** | `>= 40 tokens/sec` on MPS/GPU; `>= 15 tokens/sec` on CPU |
| **Peak Inference RAM** | `< 350 MB` total process memory (`Small` tier) |
| **Checkpoint Load Time** | `< 1.0 sec` including tokenizer hash verification |
