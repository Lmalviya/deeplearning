# Merge Report

For each concept page: the notes merged into it, conflicts resolved, corrections (with sources), ✦ added sections, and ❓ items that need your verification. Pages are listed in learning order. The site's **Gotcha Log** (`/gotchas/`) shows every correction and conflict too, and you can search and filter it.

Legend: ✎ corrected · ⚖ resolved conflict · ↻ updated practice · ✦ added · ❓ needs verification

---

## Foundations

### Distance and Similarity Metrics — `foundations/math/distance-and-similarity`
- **Merged:** `re/distance.md`
- **✎ Corrected:** the note said cosine and 1 − cos are not metrics (true) but gave no fix. Added that angular distance θ/π, and Euclidean distance on unit vectors, are true metrics with the same ranking (Wikipedia, Cosine similarity).
- **Cleaned up:** removed leftover citation artefacts (`(cite index=…)`) from a web-research tool.
- **✦ Added:** vector playground, Minkowski calculator, NumPy code (output verified), Math/Cost/Interview tabs, gotchas, practice.
- **❓ Verify:** none.

### Cosine Similarity Pitfalls — `foundations/math/cosine-similarity-pitfalls`
- **Merged:** `re/cosine_similarity_issues.md`; anisotropy figure reference from `llm_basic/05_bert_and_sbert.ipynb`.
- **Checked:** the gauge-transform worked example (0.956 → 0.894) is correct.
- **✦ Added:** a precision note that rotations preserve cosine and only non-orthogonal rescalings break it, and that whether the freedom survives depends on regularisation (Steck et al., 2024). Also: the gauge calculator, the anisotropy floor plot (r²/(r²+1)), whitening code (output verified), named sources (Ethayarajh 2019, Su et al. 2021, Godey et al. 2024).
- **❓ Verify:** none.

### KL Divergence — `foundations/math/kl-divergence`
- **Merged:** `re/Loss_functions/Chapter_1.md` §6, `Fine_Tuning/6_Alignment_Methods/Lesson_6_3.md`, `LLM_Training/Chapter_09/lesson_06.md` §1.
- **⚖ Resolved conflict:** one note calls forward KL "mode-covering", another "mean-seeking". Both are standard names for the same behaviour; the page uses both.
- **✎ Corrected:**
  - "PPO uses a KL constraint" → that is TRPO; PPO-clip uses ratio clipping. The RLHF KL-to-reference penalty is a separate term (Schulman et al., 2017).
  - The per-token sum Σ log π/π_ref was presented as the KL. It is a single-sample estimate (k1), and its terms can be negative; added k3 (Schulman 2020; used by GRPO).
  - "β = 0.2–0.5 is the common PPO range" → published PPO-RLHF uses ≈0.01–0.05 (InstructGPT 0.02; TRL default 0.05); 0.2 was an old TRL *adaptive* starting value.
  - The "small shift ≈ 0.08 nats" example is actually ≈ 0.024 nats (computed).
- **✦ Added:** the GRPO detail (KL in the loss, k3 estimator; DAPO drops it), reverse KL for LLM distillation (MiniLLM), Jensen's-inequality proof, derivation of π* ∝ π_ref·exp(r/β), forward/reverse fitting demo, β calculator, estimator code (verified).
- **❓ Verify:** the "KL above 10 nats = dangerous drift" rule of thumb has no primary source I could find, and depends on response length.

### SVD and Low-Rank Approximation — `foundations/math/svd-low-rank` (new core page)
- **Merged:** none (missing concept).
- **✦ Added:** the whole page: decomposition, Eckart–Young, energy, storage cost, worked 2×2 example (verified), rank-k explorer, randomised SVD, links to LoRA/PiSSA/LoftQ/MLA/Linformer, code (output verified).
- **❓ Verify:** none.

### Floating-Point Formats — `foundations/numerics/floating-point-formats`
- **Merged:** `Fine_Tuning/Supplemental/Supp_Floating_Point_Formats.md`, `re/Quantization/Lesson_2.md`, `LLM_Training/Chapter_03/lesson_02.md` §2–3.
- **⚖ Resolved conflict:** the supplement says FP16's training problem is gradient *overflow*; the training lesson says *underflow*. Gradients mainly underflow (fixed by loss scaling); activations overflow (fixed by FP32 for sensitive ops).
- **✎ Corrected:**
  - "Values below 6×10⁻⁵ become zero" → FP16 subnormals reach 5.96×10⁻⁸; only values below ≈3×10⁻⁸ become 0 (IEEE 754).
  - TF32 applies only to FP32 matmuls (not BF16); about 8× FP32 on A100, not 3×; off by default for matmuls since PyTorch 1.12 (A100 whitepaper, PyTorch docs).
  - "A 7B FP32 model needs two A100-80GB GPUs" → 28 GB fits on one.
  - BF16 hardware: Ampere+ including RTX 30/40; V100/T4 lack it.
- **✦ Added:** format explorer (bits, overflow, lost-update demo), ulp formula, memory calculator, verified PyTorch code, Run-it.
- **❓ Verify:** none.

### Mixed-Precision Training — `foundations/numerics/mixed-precision-training`
- **Merged:** `Supp_Floating_Point_Formats.md` (mixed precision and memory sections), `LLM_Training/Chapter_03/lesson_02.md`, `Issues_and_Debugging/05_llm_transformer.md` §E3.
- **✎ Corrected:**
  - Memory table: mixed precision is ≈16 B/param = **112 GB** for 7B, not ≈70 GB; same as FP32. Savings are activations and speed (ZeRO paper).
  - "The FP32→BF16 cast is free, just a view" → it is a 2-byte copy.
  - "BF16 used by GPT-3 onward" → GPT-3 trained on V100s (no BF16), so FP16.
- **↻ Updated practice:** `torch.cuda.amp.GradScaler()` → `torch.amp.GradScaler("cuda")`; added the missing `scaler.unscale_` before clipping.
- **✦ Added:** step-through of one mixed-precision step, memory bars (FP32 vs mixed vs pure BF16), "when is an update lost" maths, production notes (DeepSpeed/FSDP/FP8).
- **❓ Verify:** none.

### Straight-Through Estimator — `foundations/numerics/straight-through-estimator` (new core page)
- **Merged:** STE paragraph and gradient-of vs gradient-through table from `Fine_Tuning/3_PEFT_Methods/Lesson_3_5.md`.
- **✎ Corrected:** "STE degrades badly at 4-bit (why QLoRA avoids it)" → STE-based QAT is the standard way to make strong 4-bit models (Gemma 3 QAT, Llama 3.2 QAT+LoRA). QLoRA avoids it for **memory**: QAT needs full-precision latent weights and optimizer states.
- **✦ Added:** everything else: clipped STE, detach trick, uses (QAT, binary nets, VQ-VAE), plot, verified worked example and code.

### FP8 — `foundations/numerics/fp8` (new stub)
- **✦ Added:** E4M3/E5M2, scaling, H100 throughput, uses (FA-3, FP8 KV cache, DeepSeek-V3).

### GLU and SwiGLU — `foundations/building-blocks/swiglu`
- **Merged:** `llm_basic/06_llm_architecture_comparision.ipynb` § SwiGLU (and its two SVG figures).
- **✎ Corrected:**
  - "Third matrix increases FLOPs even after adjusting d_ff" → at d_ff = 8d/3, parameters and FLOPs equal a 4d FFN (8d²); gate and up projections are fused in practice.
  - "Shazeer tested eight GLU variants; SwiGLU consistently lowest" → eight FFN variants (five gated); GEGLU and SwiGLU nearly tied as best (Shazeer 2020).
- **✦ Added:** SiLU naming, LLaMA w1/w2/w3 mapping, activation/gradient plot, FFN calculator, worked gating example (verified), PyTorch module (verified), breakit (swapped gate/up).
- **❓ Verify:** none.

### Activation Functions — stub · Residual Connections — stub · Backpropagation and Autograd — stub
- **Merged:** topic list in `deep_learning_topics_index.md`; `LLM_Training/Chapter_03/lesson_01.md` §5 (residual gradient argument) and §6 (backward pass); `re/Normalization/Appendix.md` (residual).
- **✦ Added:** plots and calculators, cost notes (backward ≈ 2× forward, activation memory).

### Softmax — `foundations/building-blocks/softmax` (demo stub expanded)
- **Merged:** existing demo page; `re/Loss_functions/Chapter_2.md` §4 softmax.
- **✦ Added:** shift invariance proof, log-sum-exp, temperature, Jacobian and saturation, softmax+CE gradient p − y with derivation, worked example and code (verified), interview, production.
