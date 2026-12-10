# QLoRA — Interview Question Bank (Active Recall)

## How to use this file for revision

1. **Read the question → close your eyes → answer out loud** (or write 2–3 lines). Don't open the answer first.
2. Open the answer. Count how many **"Must mention"** points you hit.
   - All points → ✅ (move on)
   - Missed 1 → ⚠️ (revisit in 3 days)
   - Missed 2+ or blanked → ❌ (revisit tomorrow)
3. Mark the box next to the question: `[✅]`, `[⚠️]`, `[❌]`.
4. **Next revision:** only do ⚠️ and ❌ first, then a random 5 ✅ ones. Spaced repetition: day 1 → day 3 → day 7 → day 14.
5. The **🔑 hook** line is a memory trigger — if you blank, read only the hook and try again before opening the full answer.

Difficulty: 🟢 Easy · 🟡 Medium · 🔴 Tricky

---

## A. Fundamentals

### Q1 🟢 What is QLoRA in one or two lines? `[  ]`
🔑 hook: *frozen 4-bit base + 16-bit adapters*
<details><summary>Answer</summary>

**Must mention:** frozen base · 4-bit NF4 · LoRA trained · gradients flow through base into LoRA · no performance loss

**Interview answer:** QLoRA fine-tunes LLMs by freezing the pretrained model and storing it in 4-bit NormalFloat, while training small LoRA adapters in BF16. Gradients are backpropagated through the frozen 4-bit weights into the adapters. It matches 16-bit full fine-tuning quality at a fraction of the memory.
</details>

### Q2 🟢 What are the three innovations of QLoRA? `[  ]`
🔑 hook: *N-D-P*
<details><summary>Answer</summary>

**Must mention:** NF4 · Double Quantization · Paged Optimizers (+ one line on what each does)

**Interview answer:**
1. **NF4** — a 4-bit data type optimal for normally distributed weights.
2. **Double Quantization** — quantizes the quantization constants to save ~0.37 bits/param.
3. **Paged Optimizers** — use NVIDIA unified memory to move optimizer states to CPU during memory spikes, avoiding OOM.
</details>

### Q3 🟢 How much memory does QLoRA save? Give the headline number. `[  ]`
🔑 hook: *780 → 48*
<details><summary>Answer</summary>

**Must mention:** 65B model · >780 GB → <48 GB · single GPU · no performance loss

**Interview answer:** Fine-tuning a 65B model drops from over 780 GB of GPU memory with 16-bit full fine-tuning to under 48 GB, so it fits on a single 48 GB GPU, with no drop in runtime or predictive performance versus 16-bit.
</details>

### Q4 🟢 What is the difference between storage data type and computation data type in QLoRA? `[  ]`
🔑 hook: *store small, compute big*
<details><summary>Answer</summary>

**Must mention:** storage = NF4 · compute = BF16 · dequantize on the fly · no native NF4 matmul

**Interview answer:** Weights are *stored* in NF4 to save memory, but GPUs can't multiply in NF4. So before each matmul the layer's weights are dequantized to BF16, the computation runs in BF16, and the temporary BF16 copy is discarded.
</details>

### Q5 🟢 What is frozen and what is trained? `[  ]`
🔑 hook: *base frozen, adapters learn*
<details><summary>Answer</summary>

**Must mention:** base weights frozen in NF4 · LoRA A, B trained in BF16 · only LoRA has optimizer states

**Interview answer:** All pretrained weights are frozen and stored in NF4. Only the LoRA matrices A and B, kept in BF16, receive weight gradients and have optimizer states.
</details>

### Q6 🟢 LoRA vs QLoRA — what's the difference? `[  ]`
🔑 hook: *same adapters, base precision differs*
<details><summary>Answer</summary>

**Must mention:** LoRA base in 16-bit · QLoRA base in 4-bit · + DQ + paged optimizers · memory comparison

**Interview answer:** Both freeze the base and train low-rank adapters. LoRA keeps the frozen base in 16-bit (65B ≈ 130 GB), while QLoRA stores it in 4-bit NF4 (≈ 33 GB) and adds Double Quantization and paged optimizers. The trade-off is extra compute for dequantization.
</details>

---

## B. Quantization & NF4

### Q7 🟡 Why block-wise quantization? Why not one scale for the whole tensor? `[  ]`
🔑 hook: *outlier ruins everyone*
<details><summary>Answer</summary>

**Must mention:** outliers · absmax too large · bins wasted · blocks isolate outliers · block size 64 · trade-off: more constants

**Interview answer:** With one absmax for the whole tensor, a single outlier stretches the range, and most values crowd into a few bins, causing large error. Splitting into blocks of 64, each with its own scale, confines an outlier's damage to its own block. The cost is more constants to store, which is why Double Quantization exists.
</details>

### Q8 🔴 When we quantize to NF4, do we store the actual value or the bin? What's used at dequantization? `[  ]`
🔑 hook: *index in, table × scale out*
<details><summary>Answer</summary>

**Must mention:** store 4-bit index (0–15) · not original value · not float level · fixed shared 16-value table · dequant = table[idx] × absmax · original value lost

**Interview answer:** Each block is normalized by its absmax into [-1, 1], each value is mapped to the nearest NF4 level, and only the 4-bit index of that level is stored. At dequantization we compute `NF4_TABLE[index] × absmax`. The original value is gone. We get back the bin's representative value, and the difference is the quantization error.
</details>

### Q9 🟡 Why is NF4 better than Int4 or FP4? `[  ]`
🔑 hook: *bins follow the bell curve*
<details><summary>Answer</summary>

**Must mention:** weights ≈ normal · NF4 levels = quantiles of N(0,1) · equal expected values per bin · dense levels near 0 · info-theoretically optimal · empirical: NF4 > FP4 > Int4

**Interview answer:** Pretrained weights are roughly zero-centered normal. Int4 spaces levels uniformly, which wastes levels in the sparse tails. NF4 places its 16 levels at quantiles of a normal distribution, so each bin gets an equal expected share of weights. That gives more resolution near zero, where most weights are. Empirically NF4 beats FP4 and Int4, and with DQ it matches 16-bit.
</details>

### Q10 🟡 Why is NF4 asymmetric, and why does it need an exact zero? `[  ]`
🔑 hook: *16 is even → no middle*
<details><summary>Answer</summary>

**Must mention:** 16 levels even → symmetric set can't contain 0 · zero needed for padding/zero-valued elements · 8 positive + 8 negative + 0 (duplicate zero removed)

**Interview answer:** With an even number of levels, a symmetric set has no exact 0. Zero must be representable exactly so that zero values (e.g. padding) aren't distorted. So NF4 builds the positive and negative halves from slightly different quantile sets, giving 7 negative levels, 0, and 8 positive levels.
</details>

### Q11 🔴 NF4 assumes normal weights. What if a block isn't normal? `[  ]`
🔑 hook: *absmax normalizes scale, not shape*
<details><summary>Answer</summary>

**Must mention:** absmax fixes scale per block · shape mismatch → more error · small blocks help · outliers handled by block isolation · LoRA can compensate partly

**Interview answer:** Absmax normalization fixes the scale of each block but not its shape. If a block is heavily skewed or has outliers, the NF4 levels fit less well and the error grows. Small block sizes limit the damage, and LoRA adapters trained on top of the quantized model can partly correct it. In practice most LLM weight blocks are close enough to normal.
</details>

### Q12 🟡 Where does quantization error come from, and is it fixed or changing during training? `[  ]`
🔑 hook: *rounding once, frozen forever*
<details><summary>Answer</summary>

**Must mention:** nearest-level rounding · error fixed since base is frozen · quantization done once at load · LoRA learns on top of quantized weights

**Interview answer:** The error comes from rounding each normalized weight to the nearest of 16 levels. Since the base is quantized once and never updated, the error is fixed for the whole run. LoRA is trained on the quantized model, so it can learn to compensate.
</details>

---

## C. Double Quantization

### Q13 🟡 Why do we need Double Quantization? Show the overhead calculation. `[  ]`
🔑 hook: *32/64 = 0.5*
<details><summary>Answer</summary>

**Must mention:** one FP32 constant per 64 weights · 32/64 = 0.5 bits/param · so "4-bit" is really 4.5 · ~4 GB on 65B

**Interview answer:** Block size 64 with FP32 absmax constants adds 32/64 = 0.5 bits per parameter, so the model is effectively 4.5-bit. For 65B parameters that's about 4 GB of constants alone. DQ quantizes these constants to shrink that overhead.
</details>

### Q14 🔴 Explain how DQ works and compute the new overhead. `[  ]`
🔑 hook: *8/64 + 32/(64·256)*
<details><summary>Answer</summary>

**Must mention:** first-level constants (c2) quantized to FP8 · block size 256 · second-level FP32 constants (c1) · subtract mean (all positive) · 0.127 bits · saves 0.373 bits ≈ 3 GB on 65B

**Interview answer:** The FP32 first-level constants are treated as a new tensor and quantized to 8-bit floats in blocks of 256. Because absmax values are all positive, the mean is subtracted first so symmetric quantization can be used. Each block of 256 gets one FP32 second-level constant. Overhead = 8/64 + 32/(64×256) ≈ 0.125 + 0.002 = 0.127 bits/param, which saves 0.373 bits/param, about 3 GB on a 65B model.
</details>

### Q15 🟡 Why FP8 and block size 256 for the second quantization? `[  ]`
🔑 hook: *no degradation observed*
<details><summary>Answer</summary>

**Must mention:** 8-bit constants showed no performance drop · large block OK because overhead of c1 is tiny already · empirically chosen

**Interview answer:** The authors observed no degradation when quantizing constants to 8-bit, in line with earlier 8-bit work. A large block of 256 is fine because the second-level constants add only 32/(64×256) ≈ 0.002 bits/param, so there's no need for smaller blocks.
</details>

### Q16 🟡 Walk me through dequantizing one weight when DQ is on. `[  ]`
🔑 hook: *dequant twice*
<details><summary>Answer</summary>

**Must mention:** step 1: c2 = dequant(c1, c2_FP8) + mean · step 2: W = NF4_TABLE[idx] × c2 · result BF16

**Interview answer:** First recover the block's absmax: dequantize the FP8 constant using its FP32 second-level constant and add back the mean. Then look up the weight's 4-bit index in the NF4 table and multiply by that absmax. The result is a BF16 weight used for the matmul.
</details>

---

## D. Paged Optimizers

### Q17 🟡 What problem do paged optimizers solve, and where do the memory spikes come from? `[  ]`
🔑 hook: *long batch + checkpointing = spike*
<details><summary>Answer</summary>

**Must mention:** memory spikes · gradient checkpointing + long sequences · OOM crashes · NVIDIA unified memory · optimizer states evicted to CPU · paged back for update step

**Interview answer:** Training memory isn't flat. A mini-batch with long sequences, especially when gradient checkpointing recomputes activations, can spike past GPU capacity and crash. Paged optimizers allocate optimizer states in NVIDIA unified memory. When the GPU runs out, those pages are automatically evicted to CPU RAM, and they're paged back when the optimizer step needs them.
</details>

### Q18 🔴 Why page the optimizer states specifically, not weights or activations? `[  ]`
🔑 hook: *only needed at step time*
<details><summary>Answer</summary>

**Must mention:** optimizer states only used in the update step · not needed in forward/backward · weights and activations needed constantly → paging them would kill speed

**Interview answer:** Optimizer states are only touched during the optimizer update, not during forward or backward, which is where the spikes happen. So they can sit in CPU RAM during the spike at little cost. Weights and activations are used constantly, so paging them would cause heavy PCIe traffic and big slowdowns.
</details>

### Q19 🟡 Is paging free? `[  ]`
🔑 hook: *PCIe isn't free*
<details><summary>Answer</summary>

**Must mention:** transfer cost over PCIe · fine if spikes are rare · slows training if memory is constantly over budget

**Interview answer:** No. Moving pages over PCIe costs time. It's cheap when paging only happens during occasional spikes, but if you're constantly over GPU memory, training slows a lot. It's a safety net, not a replacement for fitting in memory.
</details>

---

## E. Training Mechanics (most asked tricky ones)

### Q20 🔴 If I remove the LoRA parameters, can I fine-tune the 4-bit model directly? Why not? `[  ]`
🔑 hook: *tiny step can't jump a bin*
<details><summary>Answer</summary>

**Must mention (at least 3):** updates smaller than bin gap → rounded away · rounding not differentiable (zero gradient) · need FP32 master weights + Adam states → memory back to full fine-tuning · NF4 is storage-only, no arithmetic · full ∂E/∂W memory

**Interview answer:** Not effectively. NF4 weights are indices into 16 levels, and a gradient step at lr ~1e-4 is far smaller than the gap between levels, so after re-quantizing the weight snaps back to the same bin and the update is lost. Quantization is also non-differentiable, so it would need tricks like a straight-through estimator. Making updates stick would require a high-precision master copy, gradients, and Adam states for every weight, which brings memory back to full fine-tuning levels. LoRA avoids all of this: the base is never updated, and learning happens in small, continuous BF16 adapters.
</details>

### Q21 🔴 "Backpropagates gradients through a frozen 4-bit model" — what does that mean? Which gradients are computed? `[  ]`
🔑 hook: *through W, not for W*
<details><summary>Answer</summary>

**Must mention:** ∂E/∂L (LoRA) computed · ∂E/∂X (input grads) computed · ∂E/∂W NOT computed · W needed in chain rule to pass gradient to earlier layers

**Interview answer:** Earlier layers' LoRA adapters need the gradient to flow back through every later layer. So for each layer we compute ∂E/∂X, which needs W (∂E/∂X = ∂E/∂Y · Wᵀ + LoRA term), and ∂E/∂L for the adapters. We never compute ∂E/∂W for the frozen base, which saves both memory and compute. Gradients flow *through* W but are never computed *for* W.
</details>

### Q22 🟡 Why do we dequantize again in the backward pass? `[  ]`
🔑 hook: *Wᵀ in the chain rule*
<details><summary>Answer</summary>

**Must mention:** ∂E/∂X needs Wᵀ · BF16 copy was discarded after forward · storing it would defeat memory savings

**Interview answer:** Computing the input gradient needs Wᵀ in BF16. The BF16 copy from the forward pass was thrown away to save memory, since keeping it would mean holding the model in 16-bit. So W is dequantized again in the backward pass. That's part of why QLoRA is slower than LoRA.
</details>

### Q23 🟡 Is QLoRA faster or slower than 16-bit LoRA? `[  ]`
🔑 hook: *trade compute for memory*
<details><summary>Answer</summary>

**Must mention:** slower per step · dequant in forward + backward · trades compute for memory · but enables bigger models / bigger batch on same hardware

**Interview answer:** Usually slower per step, because every layer is dequantized in both forward and backward passes, plus there's the cost of gradient checkpointing. QLoRA trades compute for memory. The benefit is that it lets you train much larger models on hardware where 16-bit LoRA wouldn't fit at all.
</details>

### Q24 🔴 Which LoRA hyperparameter mattered most in the paper? Does rank r matter? `[  ]`
🔑 hook: *where > how big*
<details><summary>Answer</summary>

**Must mention:** adapters on ALL linear layers was critical · q,v-only didn't match full FT · r had little effect (8–256) once all layers covered

**Interview answer:** Placement mattered most. LoRA on only query and value projections didn't match full fine-tuning, but LoRA on all linear layers (attention and MLP) did. Once all layers were covered, rank had little effect: r from 8 to 256 performed similarly.
</details>

### Q25 🔴 In QLoRA's memory footprint, what dominates on the trainable side, and what does that imply? `[  ]`
🔑 hook: *567 vs 26*
<details><summary>Answer</summary>

**Must mention:** LLaMA-7B example: 4-bit model ~5 GB, activation gradients ~567 MB, LoRA params ~26 MB · activations dominate · so adding more adapters is cheap

**Interview answer:** In the paper's LLaMA-7B example, the 4-bit base was about 5 GB, LoRA input (activation) gradients about 567 MB, and LoRA parameters only about 26 MB. Activation gradients dominate, so you can put adapters on all layers with almost no memory cost. To cut memory further, use gradient checkpointing, not a smaller r.
</details>

### Q26 🟡 Which layers are NOT quantized, and why? `[  ]`
🔑 hook: *small but sensitive*
<details><summary>Answer</summary>

**Must mention:** embeddings, LayerNorm, lm_head stay higher precision · they're small · sensitive to precision · LayerNorm cast to FP32 for stability (prepare_model_for_kbit_training)

**Interview answer:** Only the linear layers inside transformer blocks are quantized. Embeddings, LayerNorms and usually the lm_head stay in higher precision because they're a small share of parameters but sensitive to precision errors. LayerNorms are often cast to FP32 for numerical stability during training.
</details>

### Q27 🟡 Why BF16 as compute dtype rather than FP16? `[  ]`
🔑 hook: *range > precision*
<details><summary>Answer</summary>

**Must mention:** BF16 has FP32's exponent range · FP16 max ~65504 → overflow/NaN · no loss scaling needed

**Interview answer:** BF16 has the same 8-bit exponent as FP32, so it has the same dynamic range. FP16 overflows above ~65504, which can produce NaNs in activations or gradients and needs loss scaling. BF16 trades a little mantissa precision for stability, which suits training better.
</details>

### Q28 🔴 Can LoRA compensate for quantization error? `[  ]`
🔑 hook: *adapters learn on the noisy base*
<details><summary>Answer</summary>

**Must mention:** LoRA is trained on top of the quantized weights · learns the task AND partially corrects quantization error · this is why 4-bit QLoRA matches 16-bit

**Interview answer:** Partly, yes. The adapters are optimized against the quantized model's outputs, so the loss pushes them to fix whatever the quantization error broke as well as to learn the task. That's one reason 4-bit QLoRA can match 16-bit fine-tuning. It is low-rank, so it can't undo every error.
</details>

---

## F. Deployment

### Q29 🔴 After training, can you merge the LoRA weights into the 4-bit base? `[  ]`
🔑 hook: *merge → requantize → new error*
<details><summary>Answer</summary>

**Must mention:** not cleanly · W_NF4 + BA must be re-quantized · new rounding error, which the adapter wasn't trained to fix · common practice: merge into FP16 base · optionally re-quantize (GPTQ/AWQ/GGUF) · QA-LoRA addresses this

**Interview answer:** Not cleanly. The merged weight W + (α/r)BA is no longer on the NF4 grid, so it must be re-quantized, which adds new rounding error the adapter never learned to correct. The usual approach is to load the base in FP16/BF16, merge, and deploy that, or re-quantize with a method like GPTQ/AWQ and re-evaluate. The alternative is to keep the 4-bit base with a separate adapter. Follow-up work like QA-LoRA was designed to make the merge cleaner.
</details>

### Q30 🟡 What are your options for serving a QLoRA-trained model? `[  ]`
🔑 hook: *separate vs merged*
<details><summary>Answer</summary>

**Must mention:** (a) 4-bit base + adapter: low memory, swappable adapters, slight latency · (b) merged FP16: no adapter overhead, more memory · (c) merged then re-quantized: low memory, check accuracy

**Interview answer:** (a) Keep the 4-bit base and load the adapter separately. This uses little memory and lets you swap adapters per task, at a small latency cost. (b) Merge into a 16-bit base, which gives no adapter overhead but needs full 16-bit memory. (c) Merge and then re-quantize for inference, which saves memory but needs accuracy validation.
</details>

### Q31 🟡 QLoRA quantization vs GPTQ/AWQ — what's the difference? `[  ]`
🔑 hook: *data-free training vs calibrated inference*
<details><summary>Answer</summary>

**Must mention:** QLoRA: data-free, block-wise NF4 round-to-nearest, done at load, for training · GPTQ/AWQ: post-training quantization using calibration data to minimize output error, for inference

**Interview answer:** QLoRA's quantization is simple and data-free: block-wise NF4 round-to-nearest done at load time, used as a frozen base for training. GPTQ and AWQ are post-training quantization methods that use calibration data (GPTQ uses second-order information; AWQ protects salient weights based on activations) to minimize error, and they target fast inference.
</details>

---

## G. Results, Data & Evaluation

### Q32 🟢 What is Guanaco and what were its results? `[  ]`
🔑 hook: *99.3% in 24 h*
<details><summary>Answer</summary>

**Must mention:** chatbot family trained with QLoRA on OASST1 · 65B reached 99.3% of ChatGPT on Vicuna benchmark · 24 h on one GPU · 33B on 24 GB consumer GPU

**Interview answer:** Guanaco is the paper's chatbot family, fine-tuned with QLoRA on the OASST1 dataset. The 65B model reached 99.3% of ChatGPT's performance on the Vicuna benchmark (judged by GPT-4) after 24 hours on a single GPU. The 33B version trains on a 24 GB consumer GPU in under 12 hours.
</details>

### Q33 🟡 What did the paper find about data? `[  ]`
🔑 hook: *9k beats 450k*
<details><summary>Answer</summary>

**Must mention:** quality > quantity (9k OASST1 beat 450k FLAN v2 for chat) · dataset suitability matters · MMLU ≠ chatbot ability · train on responses only

**Interview answer:** Data quality matters more than size: 9k OASST1 samples beat a 450k FLAN v2 subset for chatbot quality. Strong MMLU scores (like FLAN v2's) didn't translate into chat quality, so you need to evaluate on the target task. Computing the loss only on the response tokens also helped.
</details>

### Q34 🟡 How did they evaluate chatbots, and what's wrong with GPT-4 as a judge? `[  ]`
🔑 hook: *first answer bias*
<details><summary>Answer</summary>

**Must mention:** GPT-4 judge + human raters + Elo tournaments · system-level agreement with humans · order bias (favors first response) · disagreements per example

**Interview answer:** They used GPT-4 as a judge, human raters, and Elo-style tournaments between models. GPT-4 broadly agreed with humans in model rankings but had biases, notably an order effect where it favors the first response shown, and it often disagreed with humans on individual examples. The authors warned that chatbot benchmarks are unreliable.
</details>

### Q35 🟡 Fixed memory budget: bigger model in 4-bit or smaller model in 16-bit? `[  ]`
🔑 hook: *more params at fewer bits*
<details><summary>Answer</summary>

**Must mention:** 4-bit QLoRA matches 16-bit · so for the same memory, a bigger 4-bit model wins

**Interview answer:** Generally the bigger 4-bit model. QLoRA showed 4-bit NF4 fine-tuning matches 16-bit, so precision isn't the bottleneck. A larger model at 4 bits uses the memory budget better than a smaller model at 16 bits.
</details>

### Q36 🟢 What are QLoRA's limitations? `[  ]`
🔑 hook: *scale, speed, eval, bits*
<details><summary>Answer</summary>

**Must mention (any 3):** no full-FT baseline at 33B/65B · slower per step · limited benchmarks · other bit-widths and PEFT methods not explored · GPT-4 eval bias · merging issue

**Interview answer:** The paper couldn't confirm that QLoRA matches full 16-bit fine-tuning at 33B and 65B, because those baselines were too expensive to run. Evaluation covered a limited set of benchmarks, and other bit-widths like 3-bit weren't explored. In practice it's slower per step than LoRA because of dequantization, and merging adapters into 4-bit weights isn't lossless.
</details>

---

## H. Scenario / Practical

### Q37 🔴 You have one 24 GB GPU and must fine-tune a 33B model. What's your setup? `[  ]`
🔑 hook: *NF4 + DQ + paged + checkpointing*
<details><summary>Answer</summary>

**Must mention:** 33B × 0.5 byte ≈ 16.5 GB · NF4 + double quant · BF16 compute · LoRA all linear layers · gradient checkpointing · paged AdamW · small micro-batch + gradient accumulation · moderate seq length

**Interview answer:** Load in 4-bit NF4 with double quantization: about 16.5 GB for weights plus about 0.5 GB of constants. Use BF16 compute, LoRA on all linear layers (r 16–64), gradient checkpointing, paged AdamW, a micro-batch of 1–2 with gradient accumulation, and a capped sequence length with group-by-length. Activations are the remaining budget, so sequence length and batch size are what I'd tune.
</details>

### Q38 🔴 Your QLoRA run hits OOM halfway through, or the loss goes NaN. What do you check? `[  ]`
🔑 hook: *long batch, dtype, LR, norms*
<details><summary>Answer</summary>

**Must mention:** OOM → long-sequence batch spike → paged optimizer, checkpointing, max length, smaller micro-batch · NaN → FP16 compute (switch to BF16), LR too high, LayerNorms in FP32, grad clipping (0.3)

**Interview answer:** OOM midway usually comes from an unusually long batch. I'd enable paged optimizers and gradient checkpointing, cap the maximum length, and reduce the micro-batch while increasing accumulation. For NaNs I'd make sure compute is BF16 rather than FP16, lower the learning rate, keep LayerNorms in FP32, and clip gradients (the paper used max grad norm 0.3).
</details>

### Q39 🟡 Write the key HuggingFace config for QLoRA. `[  ]`
🔑 hook: *4 flags in BitsAndBytesConfig*
<details><summary>Answer</summary>

**Must mention:** load_in_4bit · bnb_4bit_quant_type="nf4" · bnb_4bit_use_double_quant=True · bnb_4bit_compute_dtype=bfloat16 · prepare_model_for_kbit_training · LoraConfig target all linear · optim="paged_adamw_32bit"

```python
BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                   bnb_4bit_use_double_quant=True,
                   bnb_4bit_compute_dtype=torch.bfloat16)
model = prepare_model_for_kbit_training(model)
LoraConfig(r=64, lora_alpha=16, target_modules=[all linear], lora_dropout=0.05)
TrainingArguments(optim="paged_adamw_32bit", max_grad_norm=0.3, ...)
```
</details>

### Q40 🔴 Estimate QLoRA memory for a 7B model. `[  ]`
🔑 hook: *params × 4.127 / 8*
<details><summary>Answer</summary>

**Must mention:** 7B × 4 bits ≈ 3.5 GB · + constants (0.127 bits) ≈ 0.1 GB · non-quantized layers (embeddings/lm_head) add some · LoRA + Adam small · activations depend on batch/seq · total ~5–6 GB at batch 1

**Interview answer:** Weights: 7B × 4 bits ≈ 3.5 GB, plus about 0.1 GB of DQ constants, plus the unquantized embeddings and lm_head in 16-bit. The paper measured about 5 GB for the 4-bit LLaMA-7B. LoRA parameters and their Adam states add tens to hundreds of MB. Activations then scale with batch size and sequence length, so the total at batch size 1 is about 5–6 GB.
</details>

---

## Score tracker

| Date | ✅ | ⚠️ | ❌ | Weak questions |
|---|---|---|---|---|
| | | | | |
| | | | | |
| | | | | |

**Interview-ready target:** all 🔴 questions ✅ twice in a row on different days.