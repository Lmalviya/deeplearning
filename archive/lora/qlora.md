# QLoRA: Efficient Finetuning of Quantized LLMs — Complete Notes

**Paper:** *QLoRA: Efficient Finetuning of Quantized LLMs* — Tim Dettmers, Artidoro Pagnoni, Ari Holtzman, Luke Zettlemoyer (University of Washington), 2023 (arXiv 2305.14314, NeurIPS 2023)

> NF4 is covered in depth in my separate NF4 notes. Here it is summarized only as far as needed to understand QLoRA.

---

## 1. One-line summary

QLoRA **freezes a pretrained LLM, stores its weights in 4-bit NormalFloat (NF4)**, and trains small **LoRA adapters in 16-bit (BF16)**. Gradients are backpropagated **through** the frozen 4-bit model **into** the LoRA adapters. Three tricks keep memory low: **NF4**, **Double Quantization**, and **Paged Optimizers**.

**Headline result:** finetuning a **65B** model drops from **>780 GB** of GPU memory (16-bit full finetuning) to **<48 GB** (one GPU), **without losing** task performance compared with 16-bit full finetuning or 16-bit LoRA.

---

## 2. The problem QLoRA solves

### 2.1 Memory cost of full finetuning (16-bit, Adam)

Per parameter, roughly:

| Item | Bytes / param |
|---|---|
| Weights (FP16/BF16) | 2 |
| Gradients (FP16/BF16) | 2 |
| Adam first moment *m* (FP32) | 4 |
| Adam second moment *v* (FP32) | 4 |
| FP32 master copy of weights (mixed precision) | 4 |
| **Total** | **~16 bytes** |

For 65B parameters: 65 × 10⁹ × ~12–16 bytes ≈ **>780 GB** — plus activations. That needs a multi-node GPU cluster.

### 2.2 Why LoRA alone is not enough

LoRA removes gradients and optimizer states for the base model (it's frozen), but the **frozen weights still sit in 16-bit**: 65B × 2 bytes = **130 GB** just to hold the model. Still multiple GPUs.

### 2.3 Why plain quantization alone is not enough

Quantizing to 4-bit shrinks the model to ~33 GB, but you **cannot train 4-bit weights directly** (see §8). Before QLoRA, quantization was mainly an **inference-only** technique.

**QLoRA = 4-bit storage of the base model (shrinks the 130 GB) + LoRA (removes gradients/optimizer state for the base) + tricks to remove the remaining overheads.**

---

## 3. Background: LoRA (recap)

For a frozen weight matrix $W_0 \in \mathbb{R}^{d \times k}$, LoRA learns a low-rank update:

$$h = W_0 x + \Delta W x = W_0 x + \frac{\alpha}{r} B A x$$

- $A \in \mathbb{R}^{r \times k}$, $B \in \mathbb{R}^{d \times r}$, rank $r \ll \min(d,k)$
- $A$ initialized randomly (Gaussian / Kaiming), $B$ initialized to **zero** → $\Delta W = 0$ at start, so training starts exactly from the pretrained model
- $\alpha / r$ is a scaling factor (controls the effective learning rate of the adapter)
- Only $A$ and $B$ get gradients and optimizer states
- After training, $\Delta W = BA$ can be merged into $W_0$ → **no extra inference latency** (for a 16-bit base)

---

## 4. Background: Block-wise quantization

### 4.1 Absmax quantization (general idea)
Quantizing a tensor $X$ to k-bit integer:

$$X^{\text{Int8}} = \text{round}\left(\frac{127}{\text{absmax}(X)} \cdot X\right) = \text{round}(c \cdot X)$$

- $c$ = **quantization constant** (scale). Must be stored so we can dequantize: $X \approx X^{\text{Int8}} / c$.

### 4.2 Problem: outliers
If one value in the tensor is huge, absmax is huge → all other values get squashed into a few bins → most bins unused → big error.

### 4.3 Solution: block-wise quantization
Split the flattened tensor into **independent blocks** (QLoRA uses **block size 64** for weights). Each block has **its own absmax constant**. An outlier then only damages its own block of 64 values.

**Trade-off:** smaller blocks = more precise, but **more constants to store** (this motivates Double Quantization).

---

## 5. Innovation 1 — 4-bit NormalFloat (NF4) (brief)

- Pretrained weights are approximately **zero-centered normal** distributed.
- NF4 is a 4-bit data type whose **16 levels are quantiles of a standard normal N(0,1)**, normalized to [-1, 1]. Each bin gets roughly an **equal expected number of values** → "information-theoretically optimal" for normally distributed data.
- Built **asymmetrically** so that **0 is represented exactly** (important for padding/zero values): 8 positive levels from one half, 9 levels from the negative half (incl. 0), duplicate 0 removed → 16 values.
- NF4 levels (approx.):
  `-1.0, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.0911, 0.0, 0.0796, 0.1609, 0.2461, 0.3379, 0.4407, 0.5626, 0.7230, 1.0`

### 5.1 What is actually stored? (common interview trap)

**Quantize (once, at model load):**
1. Take a block of 64 weights.
2. Compute `absmax` of the block → this is the quantization constant (FP32, or FP8 with DQ).
3. Normalize: `w_norm = w / absmax` → now in [-1, 1].
4. Find the **nearest NF4 level** for each value.
5. **Store only the 4-bit index (0–15)** of that level — *not* the original value, and *not* the float level value.

**Dequantize (every forward/backward pass):**
```
w_hat = NF4_TABLE[index] * absmax
```
- The 16-entry lookup table is **fixed and shared** by the whole model.
- The original value is **lost** — only the bin's representative (the NF4 level) × scale is recovered. That's the quantization error.

**Storage cost per weight:** 4 bits (index) + overhead of the constants.

### 5.2 Results
NF4 > FP4 > Int4 in perplexity and zero-shot accuracy. NF4 + Double Quantization fully recovers 16-bit LoRA performance on MMLU; FP4 stays ~1 point behind.

---

## 6. Innovation 2 — Double Quantization (DQ)

### 6.1 Motivation
With block size 64 and FP32 constants:

$$\text{overhead} = \frac{32 \text{ bits}}{64 \text{ weights}} = 0.5 \text{ bits/param}$$

So a "4-bit" model is really **4.5 bits/param**. For 65B params, 0.5 bits/param ≈ **4 GB** just for constants.

### 6.2 How it works
**Quantize the quantization constants themselves.**

Paper notation (careful — it's a bit confusing):
- $c_2^{\text{FP32}}$ = the **first-level** constants (one per 64 weights)
- Treat all $c_2$ values as a new tensor and quantize them:
  - to **8-bit floats (FP8)** → $c_2^{\text{FP8}}$
  - with **block size 256** → each block of 256 $c_2$ values gets its own **second-level constant** $c_1^{\text{FP32}}$
- Since all $c_2$ values are **positive** (they're absmax values), the **mean is subtracted** first to center them around zero and use symmetric quantization.
- FP8 with block size 256 is chosen because 8-bit quantization of these constants showed **no performance degradation**.

### 6.3 Memory math (memorize this)

| | Bits / param for constants |
|---|---|
| Without DQ | 32/64 = **0.5** |
| With DQ | 8/64 + 32/(64 × 256) = 0.125 + 0.00195 ≈ **0.127** |
| **Saving** | **0.373 bits/param** |

For a 65B model: 0.373 × 65×10⁹ / 8 ≈ **~3 GB saved**.
Effective storage ≈ **4.127 bits/param**.

### 6.4 Dequantization with DQ (two steps)

$$\text{doubleDequant}(c_1^{\text{FP32}}, c_2^{\text{k-bit}}, W^{\text{NF4}}) = \text{dequant}(\text{dequant}(c_1^{\text{FP32}}, c_2^{\text{k-bit}}), W^{\text{4bit}}) = W^{\text{BF16}}$$

1. Recover the first-level constants: $c_2 = \text{dequant}(c_1, c_2^{\text{FP8}})$ (+ add back the mean)
2. Recover the weights: $W^{\text{BF16}} = \text{NF4\_TABLE}[idx] \times c_2$

---

## 7. Innovation 3 — Paged Optimizers

### 7.1 Problem
Memory usage during training is **spiky**. With **gradient checkpointing**, a mini-batch containing **long sequences** can suddenly need much more memory → **OOM crash**, even if average usage fits.

### 7.2 Solution
- Uses **NVIDIA Unified Memory**: automatic page-to-page transfers between **CPU RAM and GPU memory**.
- Works like OS virtual memory paging (RAM ↔ disk), but for GPU ↔ CPU.
- **Optimizer states** (Adam m, v for the LoRA params) are allocated in **paged memory**:
  - When GPU runs out of memory → states **evicted to CPU RAM**
  - When the optimizer update step needs them → **paged back to GPU**
- Result: occasional spikes don't crash training; pages move only when needed.

### 7.3 Notes
- Why optimizer states? They're only needed during the **optimizer step**, not during forward/backward → perfect candidates to temporarily move out.
- Cost: if paging happens often, there's a slowdown (PCIe transfer). The paper reports paging only matters for spikes; with typical settings no noticeable slowdown observed for the cases they measured.
- In HuggingFace: `optim="paged_adamw_32bit"` or `"paged_adamw_8bit"`.

---

## 8. QLoRA — Putting it all together

### 8.1 Storage vs compute data type (KEY CONCEPT)
- **Storage data type:** NF4 (4-bit) — how base weights sit in GPU memory
- **Computation data type:** BF16 — how math is actually done
- GPUs have no native NF4 matmul. So, **for every layer, on the fly**: dequantize NF4 → BF16, do the matmul in BF16, discard the BF16 copy.

### 8.2 Forward pass of one QLoRA linear layer

$$Y^{\text{BF16}} = X^{\text{BF16}} \cdot \text{doubleDequant}(c_1^{\text{FP32}}, c_2^{\text{k-bit}}, W^{\text{NF4}}) + X^{\text{BF16}} L_1^{\text{BF16}} L_2^{\text{BF16}}$$

- $L_1, L_2$ = LoRA matrices (the A and B), in BF16
- (scaling $\alpha/r$ applied to the LoRA branch in practice)

```
              X (BF16)
             /         \
            /           \
  W (NF4) ──dequant──> W (BF16)     L1 (BF16) ─> L2 (BF16)
   frozen       │                     trainable
                ▼                         ▼
          X · W  (BF16)            X · L1 · L2 (BF16)
                \                        /
                 \_________ + __________/
                            │
                         Y (BF16)
```

### 8.3 Backward pass — what gets gradients?
- Need $\frac{\partial E}{\partial L_i}$ (LoRA weight gradients) → **YES**, computed and updated.
- Need $\frac{\partial E}{\partial W}$ (base weight gradients) → **NO**, never computed (W is frozen). Saves memory.
- Need $\frac{\partial E}{\partial X}$ (input/activation gradients) → **YES** — to pass gradients to earlier layers' LoRA adapters. Computing $\frac{\partial E}{\partial X}$ needs $W$, so **W is dequantized to BF16 again** in the backward pass:
  $\frac{\partial E}{\partial X} = \frac{\partial E}{\partial Y} W^T + \ldots$

**This is what "backpropagating through a frozen 4-bit model into LoRA" means:** gradients *flow through* W (W is used in the chain rule), but W itself is *never updated*.

### 8.4 Training flow summary
1. Load pretrained model → quantize linear layers to NF4 (block 64) + DQ constants.
2. Attach LoRA adapters (BF16) to **all linear layers**.
3. Forward: dequant W per layer → BF16 matmul + LoRA branch.
4. Backward: dequant W again → compute input gradients; compute LoRA gradients only.
5. Optimizer step (paged AdamW) updates LoRA params only.
6. Gradient checkpointing used to reduce activation memory.

### 8.5 Memory breakdown (paper's example: LLaMA-7B, FLAN v2, batch size 1, gradient checkpointing)
| Component | Memory |
|---|---|
| 4-bit base model | ~5,048 MB |
| LoRA input gradients (activation grads) | ~567 MB |
| LoRA parameters | ~26 MB |

**Insight:** LoRA parameters are tiny; **activation gradients dominate** the trainable side. So you can afford **more adapters (all layers)** without significant extra memory.

### 8.6 Rough 65B budget
- 65B × 4 bits ≈ 32.5 GB
- DQ constants ≈ 65B × 0.127 bits ≈ ~1 GB
- LoRA params + their optimizer states: small (hundreds of MB to a few GB)
- Activations (with checkpointing) + spikes handled by paging
- **Total < 48 GB** → single 48 GB GPU

---

## 9. Why can't we finetune the 4-bit model directly (without LoRA)?

Common interview question. Multiple reasons:

1. **Discrete values / update rounding:** NF4 weights are indices into a 16-value table. A typical gradient step (lr ~1e-4) changes a weight by a tiny amount, far smaller than the gap between NF4 levels. After re-quantizing, the weight **snaps back to the same bin** → the update is lost. Training stalls.
2. **Quantization isn't differentiable:** `round()`/nearest-bin lookup has zero gradient almost everywhere. You'd need tricks like the Straight-Through Estimator (STE, used in quantization-aware training).
3. **Optimizer needs high precision:** Adam's m and v and the weight updates need high-precision accumulation. To make it work you'd keep a **full-precision master copy** of the weights + gradients + optimizer states → you're back to ~full finetuning memory, defeating the purpose.
4. **Storage dtype ≠ compute dtype:** NF4 is purely a storage format; there's no arithmetic in NF4. Every update would require dequant → update → requant with error each time.
5. **Gradient memory:** a full $\partial E/\partial W$ for every base weight would need memory (in BF16, 2 bytes/param) — 4× the size of the 4-bit model itself.

**LoRA solves this:** the base stays frozen in 4-bit (never updated, so no rounding problem), while all learning happens in small **high-precision (BF16)** adapters that receive continuous gradient updates. LoRA also **compensates for quantization error** — adapters learn on top of the *quantized* model, so they can partially correct the error.

---

## 10. Key experimental findings

### 10.1 LoRA placement matters more than rank
- Standard LoRA (only query & value projections) **does not match** full finetuning.
- Applying LoRA to **all linear layers** (q, k, v, o, gate, up, down) is the **critical hyperparameter** to match full finetuning.
- With adapters on all layers, rank **r** has little effect on performance (they tested r from 8 to 256).

### 10.2 4-bit QLoRA matches 16-bit
- On GLUE (RoBERTa-large), Super-NaturalInstructions (T5), and MMLU (LLaMA 7B–65B): **QLoRA with NF4 + DQ matches 16-bit full finetuning and 16-bit LoRA**.
- FP4 is ~1 point worse. → The data type matters; NF4 is the key to no degradation.
- Implication: for a fixed memory budget, **a bigger model in 4-bit beats a smaller model in 16-bit**.

### 10.4 Data findings
- **Data quality > data size:** 9k-sample OASST1 beat 450k-sample FLAN v2 subset for chatbot performance.
- **Dataset suitability matters more than size** for a given task.
- **MMLU performance ≠ chatbot performance**: strong MMLU (e.g., FLAN v2) doesn't imply good chat ability. Need task-specific evaluation.
- Training only on the **response/target** (not the instruction) helps.

---

## 11. Hyperparameters used (paper defaults)

| Param | Value |
|---|---|
| LoRA rank r | 64 |
| LoRA alpha | 16 |
| LoRA targets | **All linear layers** |
| LoRA dropout | 0.1 (7B, 13B), 0.05 (33B, 65B) |
| Learning rate | 2e-4 (7B, 13B), 1e-4 (33B, 65B) |
| LR schedule | constant |
| Batch size | 16 |
| Max grad norm | 0.3 |
| Adam β2 | 0.999 |
| Optimizer | Paged AdamW |
| Block size (weights) | 64 |
| Block size (DQ constants) | 256 |
| Group by length | yes (batches similar-length sequences) |

---

## 12. Practical implementation (HuggingFace + bitsandbytes + PEFT)

```python
import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig, TrainingArguments
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",            # NF4 (vs "fp4")
    bnb_4bit_use_double_quant=True,       # Double Quantization
    bnb_4bit_compute_dtype=torch.bfloat16 # computation dtype
)

model = AutoModelForCausalLM.from_pretrained("model-name", quantization_config=bnb_config)
model = prepare_model_for_kbit_training(model)  # grad checkpointing, fp32 layernorms, input grads

lora_config = LoraConfig(
    r=64, lora_alpha=16, lora_dropout=0.05,
    target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, lora_config)

args = TrainingArguments(optim="paged_adamw_32bit", learning_rate=2e-4, max_grad_norm=0.3, ...)
```

**Notes:**
- Only `nn.Linear` layers (in transformer blocks) are quantized. **Embeddings, LayerNorms, and usually `lm_head`** stay in higher precision.
- `prepare_model_for_kbit_training` casts LayerNorms to FP32 for stability and enables input gradients so gradients can flow back through frozen layers.

---

## 13. After training: inference & merging

- **Option A:** Keep 4-bit base + separate LoRA adapter (small file, MBs). Small memory, slight overhead from dequant and the extra LoRA branch.
- **Option B:** Merge. You **cannot cleanly merge** BF16 LoRA weights into NF4 weights — the merged weight would need re-quantization, which reintroduces error (and the adapter was trained to compensate for the *original* quantization error, not the new one). Common practice: load base in **FP16/BF16**, merge $W_0 + \frac{\alpha}{r}BA$, then optionally re-quantize (e.g., GPTQ/AWQ/GGUF) for deployment — with some accuracy risk.
- Later work like **QA-LoRA** addresses merge-ability with quantized weights.

---

## 14. Limitations (from the paper + practical)

- Did not prove QLoRA matches full 16-bit finetuning at **33B and 65B** scale (too expensive to run full finetuning baselines).
- Evaluation focused on MMLU, Vicuna, OA benchmarks; not all task types (e.g., BigBench, RAFT, HELM not covered thoroughly).
- Did not explore other bit-widths (e.g., 3-bit) or other PEFT methods in depth.
- Chatbot evaluation (GPT-4 judge) has biases.
- **Training speed:** dequantization adds compute overhead → QLoRA is typically **slower per step** than 16-bit LoRA (memory is traded for compute).
- Responsible-AI: Guanaco is not fully safety-aligned.

---

## 15. Quick-revision cheat sheet

- **What's frozen?** Base model, stored in NF4.
- **What's trained?** LoRA adapters, in BF16.
- **Storage dtype / compute dtype:** NF4 / BF16.
- **What's stored for each weight?** 4-bit index into the NF4 table (+ one shared constant per 64 weights).
- **Dequant:** `NF4_TABLE[idx] * absmax` (absmax itself double-dequantized with DQ).
- **Block sizes:** 64 (weights), 256 (constants in DQ).
- **DQ saving:** 0.5 → 0.127 bits/param = 0.373 bits/param ≈ 3 GB on 65B.
- **Paged optimizer:** NVIDIA unified memory, evicts optimizer states to CPU on spikes.
- **Memory:** 65B: >780 GB → <48 GB.
- **Key hyperparameter:** LoRA on **all** linear layers.
- **Gradients:** flow *through* W (∂E/∂X computed), but ∂E/∂W never computed.
- **Guanaco 65B:** 99.3% of ChatGPT on Vicuna benchmark, 24 h on one GPU.
- **Data:** quality > quantity; MMLU ≠ chatbot ability.