# Phase 0 — Prerequisites & Mental Model

> 🎯 **Goal**: Before writing a single line of inference code, build the right mental model.
> Every optimization you'll learn in later phases is a *solution to a problem* introduced here.
> If you understand Phase 0 deeply, everything else clicks naturally.

---

## Task 0.1 — The LLM Inference Pipeline

### What Actually Happens When You Send "Hello" to ChatGPT?

Most people think: *"I type a message → AI reads it → AI writes a reply."*

The reality is much more interesting — and understanding it is the foundation of everything.

---

### Step 1: Tokenization

Before the model sees your text, it's converted into **tokens** (not words).

```
"Hello, how are you?" 
        ↓  tokenizer
[15496, 11, 703, 389, 345, 30]
```

- A token ≈ 0.75 words on average
- "are" = 1 token. "unbelievable" might be 3 tokens.
- This matters because **every model has a maximum token limit** (context window).

**Why it matters for inference**: The model doesn't process characters or words — it processes
integer IDs. The entire attention mechanism, KV cache, and memory is measured in **tokens**.

---

### Step 2: The Two Phases of Inference — Prefill & Decode

This is **the most important concept in Task 0.1**. Read it twice.

```
┌─────────────────────────────────────────────────────────────────┐
│                    YOUR PROMPT (Input)                          │
│   "Explain quantum computing in simple terms"                   │
│    Token 1   Token 2   Token 3  ...  Token 8                   │
└────────────────────────┬────────────────────────────────────────┘
                         │
              ┌──────────▼──────────┐
              │   PREFILL PHASE     │  ← processes ALL input tokens
              │   (parallel, fast)  │    at once (like reading)
              └──────────┬──────────┘
                         │  produces → KV Cache (stored in VRAM)
              ┌──────────▼──────────┐
              │   DECODE PHASE      │  ← generates ONE token at a time
              │  (sequential, slow) │    (like writing, word by word)
              └──────────┬──────────┘
                         │
                 "Quantum" → "computing" → "is" → "like" → ...
```

#### Prefill Phase (Reading)
- The model processes your **entire prompt at once**, in parallel.
- This is fast because transformers are built for parallel computation.
- **Output**: It generates the **KV Cache** (we'll learn this in Task 0.2) and the **first token**.
- **Analogy**: Like a student reading the entire exam question before writing.

#### Decode Phase (Writing)
- The model generates **one token at a time**, sequentially.
- Each new token depends on ALL previous tokens (that's why it's sequential).
- **Output**: One token per "step", appended to the response.
- **Analogy**: Like writing an answer one word at a time — you can't write word 5 before word 4.

> ❓ **"Why can't decode be parallel too?"**
> Because each token is *conditioned on all previous tokens*. Token 5 literally cannot exist
> without token 4. It's an autoregressive process — the output feeds back as input.

---

### Step 3: The Key Metrics — What We Measure in Inference

Once you understand Prefill vs Decode, these metrics make perfect sense:

```
User sends prompt
       │
       ▼
  [PREFILL PHASE]
       │
       │◄──── TTFT (Time To First Token) ────────────────────┐
       │      = How long until the user sees ANYTHING         │
       │      Dominated by: prompt length, model size         │
       ▼                                                      │
  First token appears ──────────────────────────────────────►│
       │
  [DECODE PHASE]
       │
       │◄──── TPS (Tokens Per Second / Throughput) ──────────┐
       │      = How fast new tokens appear on screen          │
       │      Dominated by: GPU memory bandwidth              │
       ▼
  Last token appears
       │
       └──── E2EL (End-to-End Latency) = TTFT + decode time
```

| Metric | Full Name | What it measures | Affected by |
|---|---|---|---|
| **TTFT** | Time To First Token | How long until user sees first word | Prefill speed, prompt length |
| **TPS** | Tokens Per Second | Generation speed | GPU memory bandwidth |
| **E2EL** | End-to-End Latency | Total response time | Both |
| **Throughput** | Requests/sec | How many users served | Batching efficiency |

#### TTFT vs Throughput — The Core Tension

Here's a key insight that will come up in interviews:

- **Optimizing for TTFT** = good for *interactive chatbots* (user is waiting)
- **Optimizing for Throughput** = good for *batch processing* (no one is waiting in real-time)

These two goals are often **in conflict**:
- Bigger batches → higher throughput → but higher TTFT (you wait for batch to fill)
- Smaller batches → lower TTFT → but wastes GPU capacity

> 🎓 **Interview Answer**: "TTFT and throughput are inversely related in naive systems.
> Continuous batching (used by vLLM) is specifically designed to improve throughput
> WITHOUT significantly hurting TTFT."

---

### Summary — Task 0.1

```
User prompt → Tokenize → PREFILL (parallel, all tokens at once) → KV Cache
                                                                        ↓
                                                          DECODE (one token at a time)
                                                                        ↓
                                                               Stream to user
```

**3 things to remember**:
1. Prefill = parallel (fast), Decode = sequential (slower)
2. TTFT = measured at end of prefill, TPS = measured during decode
3. TTFT vs Throughput is a fundamental trade-off

---

## Task 0.2 — GPU Memory Layout: Why VRAM is the Bottleneck

### The Big Picture: What Lives in VRAM?

When you load a model and run inference, your GPU VRAM holds **3 things**:

```
┌─────────────────────────────────────────────────────────────┐
│                        GPU VRAM                              │
│                                                              │
│  ┌──────────────────────────────────────────────────────┐   │
│  │              MODEL WEIGHTS                           │   │
│  │   (fixed size, loaded once, never changes)           │   │
│  │   7B model in FP16 = ~14 GB                          │   │
│  └──────────────────────────────────────────────────────┘   │
│                                                              │
│  ┌──────────────────────────────────────────────────────┐   │
│  │              KV CACHE                                │   │
│  │   (grows with sequence length & batch size)          │   │
│  │   The BIG dynamic memory consumer                    │   │
│  └──────────────────────────────────────────────────────┘   │
│                                                              │
│  ┌──────────────────────────────────────────────────────┐   │
│  │              ACTIVATIONS                             │   │
│  │   (temporary, used during forward pass)              │   │
│  │   Relatively small, usually ignored in planning      │   │
│  └──────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
```

---

### Part A: Model Weights — Fixed Cost

The weights are the parameters of the model (all those billions of numbers).

**How to estimate model weight memory**:

```
Formula: Memory (GB) = (parameters in billions) × (bytes per parameter)

Precision    | Bytes per param | 7B Model | 13B Model | 70B Model
─────────────┼─────────────────┼──────────┼───────────┼──────────
FP32 (float) |        4        |  28 GB   |   52 GB   |  280 GB
FP16 / BF16  |        2        |  14 GB   |   26 GB   |  140 GB
INT8         |        1        |   7 GB   |   13 GB   |   70 GB
INT4         |       0.5       | 3.5 GB   |  6.5 GB   |   35 GB
```

> 💡 **Rule of thumb**: A 7B model in FP16 needs ~14 GB VRAM just for weights.
> An NVIDIA RTX 3090 has 24 GB. After weights, you only have ~10 GB left for KV cache.

**This is why quantization matters** — INT4 lets you fit a 13B model where FP16 only fits a 7B.
(We'll explore this in Phase 4.)

---

### Part B: KV Cache — The Dynamic Bottleneck

This is the most important concept for understanding LLM serving.

**What is the KV Cache?**

In the Transformer attention mechanism, every token attends to every previous token.
To do this, it needs the **Key (K)** and **Value (V)** vectors of all past tokens.

Without caching: Recompute K and V for ALL past tokens on every single decode step.
→ Exponentially expensive! Generating 1000 tokens would recompute 1+2+3+...+1000 times.

With KV Cache: Store the K and V vectors of all past tokens in VRAM.
→ Each decode step only computes K,V for the NEW token. Massive speedup!

```
Decode Step 1: Generate token "Quantum"
  → Compute K,V for tokens [prompt..., "Quantum"]
  → Store all in KV Cache

Decode Step 2: Generate token "computing"  
  → Look up K,V for [prompt..., "Quantum"] from cache ✓ (no recompute!)
  → Compute K,V for "computing" only
  → Add to KV Cache

Decode Step N: Generate token N
  → Look up K,V for all N-1 previous tokens from cache ✓
  → Compute K,V for token N only
```

**KV Cache Memory Formula**:

```
KV Cache per token = 2 × num_layers × num_heads × head_dim × bytes_per_param

For Llama-3 8B (FP16):
= 2 × 32 layers × 32 heads × 128 head_dim × 2 bytes
= 524,288 bytes per token
≈ 0.5 MB per token

For a batch of 8 users, each with 2000 token context:
= 8 × 2000 × 0.5 MB = 8,000 MB = ~8 GB  ← just for KV cache!
```

> 🚨 **Key Insight**: KV cache grows linearly with (batch size × sequence length).
> More users or longer conversations = less VRAM for new users = serving bottleneck.
> **This is the #1 problem that vLLM's PagedAttention solves.**

---

### Part C: The Memory Fragmentation Problem

Here's something subtle but critical for understanding why PagedAttention was invented.

In traditional inference (pre-vLLM), KV cache was allocated as **contiguous blocks**:

```
Before requests arrive:
┌─────────────────────────────────────────────────────┐
│                  Free VRAM                           │
└─────────────────────────────────────────────────────┘

3 users arrive, each needs space for 512 tokens:
┌──────────┬──────────┬──────────┬────────────────────┐
│  User A  │  User B  │  User C  │    Free (wasted)   │
│ 512 slots│ 512 slots│ 512 slots│  (reserved but     │
│ (pre-aloc│(pre-alloc│(pre-alloc│   may not be used) │
└──────────┴──────────┴──────────┴────────────────────┘

Problem 1 - Over-reservation:
User A only generated 100 tokens but reserved 512 → 412 slots wasted!

Problem 2 - Fragmentation:
User B finishes. Its 512 slots are free. But they're in the MIDDLE.
A new user needing 600 tokens can't use it (not contiguous)!

┌──────────┬──────────┬──────────┬────────────────────┐
│  User A  │  FREE!   │  User C  │    Free            │
│ 100/512  │  (512)   │ 400/512  │                    │
└──────────┴──────────┴──────────┴────────────────────┘
            ↑                              ↑
      Can't combine these two free blocks for a new large request!
```

This is **exactly** the same fragmentation problem that Operating Systems had with RAM
before virtual memory was invented. (Hence the name "PagedAttention" — inspired by OS paging.)

**Solution preview (Phase 2/3)**: PagedAttention uses non-contiguous virtual pages —
like OS virtual memory — to eliminate fragmentation. A user's KV cache can be stored
in scattered 16-token "pages" anywhere in VRAM.

---

### Part D: Memory Bandwidth vs Compute — Why Decode is Different

Two GPUs might have the same TFLOPS but very different inference performance. Why?

```
TRAINING is compute-bound:
  - Large matrix multiplications dominate
  - GPU cores are fully utilized
  - Bottleneck: How fast can you compute?

INFERENCE (decode) is memory-bandwidth-bound:
  - Each decode step: read ALL model weights from VRAM → compute tiny operation → done
  - GPU cores sit idle waiting for data to load from memory
  - Bottleneck: How fast can you READ from VRAM?
```

| GPU | VRAM | Memory Bandwidth | Good for |
|---|---|---|---|
| A100 80GB | 80 GB | 2,000 GB/s | Large models, batched inference |
| H100 | 80 GB | 3,350 GB/s | Fastest inference available |
| RTX 4090 | 24 GB | 1,008 GB/s | Small models, local inference |
| T4 (free cloud) | 16 GB | 300 GB/s | Learning, small models |

> 🎓 **Interview Question**: "Why is LLM inference not simply faster on a higher TFLOPS GPU?"
> **Answer**: "Decode phase is memory-bandwidth-bound, not compute-bound. A GPU with higher
> memory bandwidth (GB/s) will have better token generation speed, not necessarily one
> with higher TFLOPS."

---

### Summary — Task 0.2

```
VRAM holds:
  1. Model Weights    → Fixed cost (14GB for 7B FP16)
  2. KV Cache         → Dynamic, grows with users × context length
  3. Activations      → Small, temporary

Key Problems:
  - Weights too big?     → Quantization (Phase 4)
  - KV cache too big?    → PagedAttention (Phase 2/3)
  - Not enough VRAM?     → Tensor Parallelism (Phase 4)
  - Decode too slow?     → Limited by memory bandwidth, not FLOPS
```

---

## Task 0.3 — Training vs Inference: Why They Need Different Optimizations

### The Fundamental Difference

Most ML engineers learn about *training* first. But inference is a completely different beast.

```
                    TRAINING                    INFERENCE
                    ────────                    ─────────
Goal:           Update weights             Generate tokens
Computation:    Forward + Backward pass    Forward pass only
Batch size:     Large (512-4096)           Variable (1 to 1000s)
Memory:         Weights + Grads +          Weights + KV Cache
                Optimizer states
                (3-4x more than weights!)
GPU usage:      Compute-bound              Memory-bandwidth-bound
Parallelism:    Data parallel works well   Harder — autoregressive
Duration:       Hours to weeks             Milliseconds per request
User-facing?    No                         Yes (latency matters!)
```

### Why Gradients Triple Your Memory Need

During training, you need to store:
- Model weights: `1x` (e.g., 14 GB for 7B FP16)
- Gradients: `1x` (same size as weights)
- Optimizer states (Adam): `2x` (momentum + variance)
- **Total: ~4x** → 7B model training needs ~56 GB VRAM minimum!

During inference: just the weights + KV cache. No gradients. No optimizer states.
That's why a model that required 8 GPUs to train can be *inferred* on 1-2 GPUs.

---

### The Latency Constraint: Inference is User-Facing

This changes everything about how you think about optimization.

```
Training: Who cares if one batch takes 200ms vs 300ms? 
          → Run it overnight, measure total time in hours.

Inference: A user is WAITING for your response.
           200ms TTFT feels fast. 2000ms TTFT feels broken.
           → Every millisecond of optimization is user-visible.
```

**This is why inference has its own entire field of optimization**:
- Quantization (smaller = faster load from memory)
- KV caching (avoid recomputation)
- Continuous batching (don't waste GPU cycles)
- Speculative decoding (tricks to generate faster)

None of these are needed during training.

---

### The Compute Pattern Difference

```
TRAINING — Large, regular matrix multiplications:
  [Batch=512, SeqLen=2048, HiddenDim=4096] × [Weights]
  → GPUs love this. All cores busy. Arithmetic intensity is HIGH.

INFERENCE PREFILL — Same as training (parallel):
  [Batch=8, SeqLen=1024, HiddenDim=4096] × [Weights]
  → Still fairly GPU-friendly.

INFERENCE DECODE — Tiny matrix × vector operations:
  [Batch=8, SeqLen=1, HiddenDim=4096] × [Weights]  ← 1 token at a time!
  → GPUs hate this. Loading 14GB of weights to do a tiny operation.
  → Memory bandwidth bottleneck.
```

> 💡 **The Decode Problem in One Sentence**: You load gigabytes of model weights from VRAM
> to GPU cores to generate a single token — the compute itself takes microseconds,
> but the MEMORY LOADING takes milliseconds. GPU cores are mostly idle.

**This motivates**:
- **Quantization**: Smaller weights → load faster from VRAM → faster decode
- **Batching**: Process 8 users at once → same weight loading cost, 8x throughput
- **Speculative Decoding**: Generate multiple tokens per weight-load cycle

---

### Summary — Task 0.3

| Aspect | Training | Inference |
|---|---|---|
| Memory | 4x model size (grads + optimizer) | 1x model size + KV cache |
| Bottleneck | Compute (TFLOPS) | Memory bandwidth (GB/s) |
| Batching | Easy (fixed) | Hard (variable length, streaming) |
| Latency matters? | No | Yes — user-facing |
| Failure mode | Training diverges | OOM, high TTFT, low TPS |

---

## 🧠 Phase 0 Complete — Check Your Understanding

Before moving to Phase 1, you should be able to answer these without looking:

**Quick Quiz**:

1. What are the two phases of LLM inference? Which is parallel, which is sequential?
2. Why can't the decode phase be parallelized?
3. What does TTFT stand for and what phase does it measure?
4. Name the 3 things that occupy GPU VRAM during inference.
5. Why does a 7B model need ~14 GB in FP16? (Hint: 7 × ?)
6. What is the KV Cache and why does it exist?
7. Why is the decode phase "memory-bandwidth-bound" and not "compute-bound"?
8. Why does training need 4x more memory than inference for the same model?
9. What problem does KV cache fragmentation cause? (Hint: wasted VRAM)
10. If TTFT and throughput are in tension, what technology (coming in Phase 3) resolves this?

**Answers**: (Try answering first, then check)

<details>
<summary>Click to reveal answers</summary>

1. **Prefill** (parallel - processes all input tokens at once) and **Decode** (sequential - one token at a time)
2. Each token depends on ALL previous tokens — the output of step N is the input of step N+1. You can't compute the future without the present.
3. **Time To First Token** — measures how long the prefill phase takes until the user sees the first output token.
4. **Model weights** (fixed), **KV Cache** (dynamic, grows with sequence length), **Activations** (temporary).
5. 7 billion parameters × 2 bytes (FP16) = 14 GB.
6. **KV Cache** stores the Key and Value vectors of all past tokens so they don't need to be recomputed on every decode step. Without it, generating 1000 tokens would require O(n²) computation.
7. Each decode step loads the entire model weight matrix from VRAM to perform a tiny operation on 1 token. The loading is the bottleneck, not the arithmetic.
8. Training needs: weights (1x) + gradients (1x) + optimizer states (2x) = 4x. Inference skips gradients and optimizer states.
9. Free memory blocks exist but are non-contiguous — new requests can't use them even though there's "enough" free memory.
10. **Continuous Batching** — it keeps GPU busy at high throughput while minimizing wait time per request.

</details>

---

## 🚀 What's Next?

You've built the mental model. Now let's **feel the pain** in Phase 1:
- Run naïve HuggingFace inference
- Watch it struggle with multiple users
- Measure real TTFT and TPS numbers
- Set the baseline that everything else will beat

This is how great engineers learn — feel the problem before learning the solution.

---

*Phase 0 Complete ✅ | Next: [Phase 1 — Baseline HuggingFace Inference](./phase_1_baseline_hf_inference.md)*
