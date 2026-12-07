# 02 — Tokenizer & Micro-GPT Neural Network Specification

## 1. Custom BPE Tokenizer Specification

### 1.1 Why a Custom Domain Tokenizer?
A standard 50k–100k vocabulary (like GPT-2/tiktoken) wastes 40–70% of a Micro-GPT's parameter budget on the token embedding matrix (`vocab_size × d_model`). Training a **byte-level BPE tokenizer** directly on our Asguard corpus with a compact vocabulary (`6,144` tokens for `Small` tier) keeps embedding parameters lean, improves token fertility on domain nouns (`Lecter`, `Asguard`, `Frostmarch`, `Helena`, `Vane`, `Thorne`), and eliminates out-of-vocabulary failures.

### 1.2 Tokenizer Parameters

| Parameter | Value | Rationale |
| :--- | :--- | :--- |
| **Algorithm** | Byte-Level BPE (via `tokenizers` library or pure-Python/Cython trainer) | Zero `<unk>` tokens; handles arbitrary UTF-8 punctuation |
| **Vocab Size** | `4,096` (`Tiny`) / `6,144` (`Small`, recommended) / `8,192` (`Medium`) | Multiple of 64 for optimal matmul tiling on GPU/MPS |
| **Min Pair Frequency** | `3` | Prevents memorizing typos or one-off noise |
| **Pre-Tokenizer** | GPT-2 / Llama-style regex splitting whitespace, contractions, punctuation, digits | Preserves clean word boundaries and apostrophes (`I've`, `king's`) |
| **Normalization** | NFC Unicode normalization; preserve capitalization | Case carries tone and proper-noun signal |

### 1.3 Reserved Special Tokens (Fixed IDs `0..15`)

Special tokens are registered at fixed indices so serialization never drifts between training and the chat harness:

| ID | Token | Purpose |
| :--- | :--- | :--- |
| `0` | `<\|pad\|>` | Sequence padding (ignored in loss via `ignore_index=0`) |
| `1` | `<\|bos\|>` | Beginning of sequence / conversation / document |
| `2` | `<\|eos\|>` | End of sequence / conversation / document |
| `3` | `<\|doc\|>` | Prefix for Corpus A document type tag |
| `4` | `<\|persona\|>` | Prefix for interlocutor persona (`wife`, `mistress`, etc.) |
| `5` | `<\|scene\|>` | Prefix for scene setting (`war_tent`, `royal_chambers`, etc.) |
| `6` | `<\|mood\|>` | Prefix for emotional tone (`tense`, `warm`, etc.) |
| `7` | `<\|user\|>` | Marks start of interlocutor utterance |
| `8` | `<\|lecter\|>` | Marks start of King Lecter's response |
| `9` | `<\|turn_end\|>` | Marks end of any speaker turn (primary stop token in chat) |
| `10..15` | `<\|reserved_0\|>` .. `<\|reserved_5\|>` | Reserved for future extensions (e.g., `<\|memory\|>`, `<\|action\|>`) |

### 1.4 Serialization & Integrity
- Save tokenizer artifacts to `checkpoints/tokenizer/tokenizer.json` and `tokenizer_meta.json`.
- Store the **SHA-256 hash** of `tokenizer.json` inside every model checkpoint; the chat harness must refuse to load a mismatched tokenizer/model pair.

---

## 2. Micro-GPT Neural Network Architecture

We build a modern, clean **decoder-only Transformer** from scratch in PyTorch (`torch.nn`), incorporating proven architectural improvements over vanilla GPT-2 (Pre-RMSNorm, RoPE, SwiGLU, Flash/SDPA attention, tied embeddings) while staying compact and readable.

### 2.1 High-Level Data Flow

```mermaid
flowchart TD
    IN["Input Token IDs: (B, T)"] --> EMB["Token Embedding: (B, T, D)"]
    EMB --> DROP["Optional Embedding Dropout"]
    DROP --> BLK["N × Transformer Decoder Block"]
    BLK --> NORM["Final RMSNorm: (B, T, D)"]
    NORM --> HEAD["LM Head Linear (Weight-Tied): (B, T, V)"]
    HEAD --> LOGITS["Next-Token Logits"]

    subgraph BLOCK["Inside Each Transformer Block"]
        direction TB
        X["x"] --> N1["RMSNorm"]
        N1 --> ATTN["Causal Multi-Head Attention + RoPE + KV-Cache"]
        ATTN --> R1["Residual Add: x = x + attn(norm(x))"]
        R1 --> N2["RMSNorm"]
        N2 --> MLP["SwiGLU FFN: W_down(SiLU(W_gate(h)) ⊙ W_up(h))"]
        MLP --> R2["Residual Add: x = x + mlp(norm(x))"]
    end
```

### 2.2 Component-Level Specifications

1. **Token Embeddings (`tok_emb`)**:
   - Shape: `(vocab_size, d_model)`.
   - **Weight Tying**: `lm_head.weight = tok_emb.weight` (no bias on `lm_head`). Saves `vocab_size × d_model` parameters (~2.36M params at `V=6144, D=384`) and improves small-model generalization.

2. **RMSNorm (Pre-Norm)**:
   - $\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{D}\sum_{i=1}^D x_i^2 + \epsilon}} \odot \gamma$, with $\epsilon = 10^{-6}$ and learnable scale $\gamma \in \mathbb{R}^D$ initialized to `1.0`.
   - No bias term. Faster and more stable than LayerNorm.

3. **Rotary Positional Embeddings (RoPE)**:
   - Applied to `Q` and `K` vectors after linear projection, before scaled dot-product attention.
   - Base frequency $\theta = 10000.0$, precomputed `cos` and `sin` caches up to `max_seq_len`.
   - Supports arbitrary KV-cache offset `pos_offset` during autoregressive generation.

4. **Causal Multi-Head Self-Attention (with GQA option)**:
   - Projections: `W_q: (D, n_heads * head_dim)`, `W_k: (D, n_kv_heads * head_dim)`, `W_v: (D, n_kv_heads * head_dim)`, `W_o: (n_heads * head_dim, D)` — all `bias=False`.
   - Uses `torch.nn.functional.scaled_dot_product_attention(..., is_causal=True)` during training (automatically dispatches FlashAttention / memory-efficient attention on CUDA and optimized kernels on MPS).
   - During cached decoding (`T_q = 1, T_kv > 1`), `is_causal=False` (the single new query attends to all cached past keys/values).

5. **SwiGLU Feed-Forward Network**:
   - $\text{FFN}(x) = W_{\text{down}}\big(\text{SiLU}(W_{\text{gate}}(x)) \odot W_{\text{up}}(x)\big)$, all `bias=False`.
   - Hidden dimension `d_ff`: rounded to a multiple of `64` near $\frac{8}{3} D$ (keeps parameter count comparable to a standard `4D` MLP while improving perplexity).

6. **Regularization & Weight Initialization**:
   - Residual & attention dropout: `0.10` during pretraining/SFT (crucial for preventing memorization on <30M token corpora), `0.0` at inference.
   - Linear & Embedding weights: Normal distribution $\mathcal{N}(0, 0.02)$.
   - Residual output projections (`W_o` and `W_down`): Scaled by $1 / \sqrt{2 \cdot n\_layers}$ to stabilize deep residual variance at initialization.

---

## 3. Model Size Tiers & Exact Parameter Budgets

| Hyperparameter | `Tiny` (Debug) | `Small` (Primary) | `Medium` (Stretch) |
| :--- | :---: | :---: | :---: |
| `vocab_size` | 4,096 | **6,144** | 8,192 |
| `max_seq_len` | 512 | **512** (or 1,024) | 1,024 |
| `n_layers` | 6 | **8** | 12 |
| `d_model` | 192 | **384** | 512 |
| `n_heads` | 6 | **6** | 8 |
| `n_kv_heads` | 6 (MHA) | **6 (MHA)** or 2 (GQA) | 4 (GQA) |
| `head_dim` | 32 | **64** | 64 |
| `d_ff` (SwiGLU) | 512 | **1,024** | 1,408 |
| `dropout` | 0.10 | **0.10** | 0.10 |
| **Tied Embeddings** | Yes | **Yes** | Yes |
| **Total Parameters** | **~3.4M** | **~16.5M** | **~46.8M** |
| **FP16 Weights Size** | ~6.8 MB | **~33 MB** | ~94 MB |

> **Recommendation**: Start by verifying the pipeline end-to-end on `Tiny` (~3.4M), then run your primary build on `Small` (~16.5M).

---

## 4. KV-Cache Specification (Inference Path)

To support fast streaming in the custom chat harness, `LecterMicroGPT.forward()` must accept and return a lightweight KV-cache:

```python
# Per-layer cache structure:
# kv_cache: list[tuple[Tensor, Tensor]] | None
#   k_cache, v_cache shape: (batch_size, n_kv_heads, cache_len, head_dim)

def forward(
    self,
    input_ids: torch.Tensor,          # (B, T)
    kv_cache: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    start_pos: int = 0,               # RoPE position offset
) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
    ...
```

### Mandatory Verification Tests (`tests/test_model.py`)
1. **Causal Invariance Test**: Modifying token at position `t + 1` must produce `0.0` change in logits at positions `0..t`.
2. **KV-Cache Equivalence Test**: Prefill `k` tokens + decode `m` tokens step-by-step with `kv_cache` must match a single full forward pass of `k + m` tokens within `atol=1e-4` (FP32: `1e-5`).
3. **Single-Batch Overfit Test**: Model must reduce cross-entropy loss on a fixed 4-sequence batch to `< 0.05` within 200 AdamW steps.
