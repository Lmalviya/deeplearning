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

### Cross-Entropy and NLL — `foundations/losses/cross-entropy`
- **Merged:** `re/Loss_functions/Chapter_2.md` §1–4, §11; `Chapter_1.md` §1, §5, §8; `Chapter_1a.md` §C.
- **✦ Added:** loss-vs-probability plot (why not MSE), entropy calculator, LM logits-memory note, verified worked example and code.
- **Checked:** all formulas and the BCE stable form are correct.

### Regression Losses — `foundations/losses/regression-losses`
- **Merged:** `Chapter_1.md` §1–4, §7–8; `Chapter_1a.md` §A, §B, §D.
- **✎ Corrected:** hinge loss kink is at margin 1 with subgradients [−1, 0] (notes said margin 0, [0, 1]); "MSE is convex" clarified as convex in the prediction, not in deep-network weights; broken MAE row in the summary table fixed.
- **✦ Added:** Huber = HuberLoss vs SmoothL1Loss scaling, Huber's noise model (Gaussian centre, Laplace tails), mean-vs-median calculator, loss/gradient plot, verified GD trajectories for MSE vs MAE, quantile loss.

### Label Smoothing — `foundations/losses/label-smoothing`
- **Merged:** `Chapter_2.md` §5.
- **⚖ Resolved conflict:** the note mixes two conventions (ε/(C−1) to wrong classes vs ε/C uniform); page uses PyTorch's ε/C and explains both.
- **✦ Added:** finite-optimum derivation and plot, confidence-penalty view, calibration/perplexity trade-off, distillation caveat (Müller et al., 2019).

### Class Imbalance — `foundations/losses/class-imbalance`
- **Merged:** `Chapter_2.md` §6–7, §9, §11; `Issues_and_Debugging/02_data.md` §B2.
- **✎ Corrected:** effective-number weighting is by Cui et al. (2019), not "He et al., 2019".
- **✦ Added:** weight calculator, focal plot, RetinaNet α = 0.25 explanation, thresholds/calibration/logit adjustment, verified code.

### Dice and IoU Loss — `foundations/losses/dice-iou-loss`
- **Merged:** `Chapter_2.md` §8. **✦ Added:** Dice = 2·IoU/(1+IoU), GIoU, CE + Dice practice, smoothing, code.

### SGD and Momentum — `foundations/optimization/sgd-and-momentum`
- **Merged:** `re/Optimizer/Chapter_1.md` §0–3, §10–11; `Issues_and_Debugging/01_optimization.md` §A7.
- **⚖ Resolved conflict:** EMA momentum form vs PyTorch's v = βv + g (10× step difference at β = 0.9).
- **✦ Added:** optimizer-race visual, κ vs √κ convergence rates, verified examples.

### AdaGrad and RMSProp — `foundations/optimization/adagrad-rmsprop`
- **Merged:** `re/Optimizer/Chapter_1.md` §2, §4–5. **✦ Added:** diagonal-preconditioner view, saddle race, verified code.

### Adam — `foundations/optimization/adam` (includes the missing concept "Adam optimizer states")
- **Merged:** `re/Optimizer/Chapter_1.md` §6, §8–11; `LLM_Training/Chapter_04/lesson_01.md` §2, §4; `lesson_02.md` §4; `Issues_and_Debugging/01_optimization.md` §A6.
- **✎ Corrected:** "bias correction negligible at t = 100" (false for β₂ = 0.999: v̂ ≈ 10.5 v; the update is 1.57e−4, not 4.96e−4); "ε is a floor on the lr" → ε caps the step.
- **✦ Added:** optimizer-state memory (8 B/param, 56 GB for 7B), 8-bit Adam, Adafactor, β₂ = 0.95 reasoning, bias-correction plot, verified worked table.

### AdamW — `foundations/optimization/adamw`
- **Merged:** Optimizer §7; LT Ch4 L1 §2–5; LT Ch4 L6 §2–4; Issues §D4; Regularization §2.
- **✎ Corrected:** "weight decay is a penalty added to the loss" (not in AdamW); worked step (see Adam).
- **✦ Added:** measured Adam+L2 vs AdamW experiment, decay calculator, parameter-group code.

### Learning-Rate Schedules — `foundations/optimization/learning-rate-schedules`
- **Merged:** `LLM_Training/Chapter_03/lesson_05.md`; Issues §A1; LT Ch4 L6 §1.
- **✦ Added:** interactive schedule plot, WSD sources (MiniCPM, Hägele 2024), LR range test, fine-tuning ranges.

### Batch Size, Tokens per Step and LR Scaling — `foundations/optimization/batch-size-scaling`
- **Merged:** `LLM_Training/Chapter_03/lesson_06.md`; Issues §A2, §A8; Issues/08 Scenario 6; Optimizer §1 (sharp vs flat minima).
- **✦ Added:** square-root LR rule for Adam (Malladi et al., 2022), critical-batch model (McCandlish et al., 2018) with plot, tokens/LR calculator, Hoffer et al. on the large-batch gap, verified code.

### Vanishing and Exploding Gradients — `foundations/optimization/vanishing-exploding-gradients`
- **Merged:** Issues §A3/A4, §C1 (RNN long-range dependency); Optimizer §10 (clipping); topic index (sigmoid vanishing).
- **✦ Added:** depth calculator, RNN singular-value maths, verified per-layer norm code (7e−15 vs 246 through 20 sigmoid layers).

### Weight Initialization — `foundations/optimization/weight-initialization`
- **Merged:** Issues §A5. **✦ Added:** variance derivation, Xavier/He formulas, GPT-2 residual scaling, verified 20-layer experiment.

### Loss Landscape Pathologies — `foundations/optimization/loss-landscape`
- **Merged:** Issues §A7; Optimizer §2. **✦ Added:** high-dimensional saddle facts (Dauphin et al., 2014), condition-number maths, optimizer race on three surfaces.

### Batch Normalization — `foundations/normalization/batch-norm`
- **Merged:** `re/Normalization/Chapter_1.md` §0–1, §6–8; notebook §Generation 1 and "Why BatchNorm fails for LLMs".
- **✎ Corrected:** running statistics are an EMA of recent batches (momentum 0.1), not "computed over the entire training set".
- **⚖ Resolved conflict:** internal covariate shift as the mechanism is contested (Santurkar et al., 2018: smoother loss landscape).
- **✦ Added:** shared NormAxes explorer, backward formula, verified code.

### Layer Normalization — `foundations/normalization/layer-norm`
- **Merged:** Chapter_1 §2; notebook §Generation 2 (two invariances). **✦ Added:** code, worked example (verified).

### RMSNorm — `foundations/normalization/rmsnorm`
- **Merged:** Chapter_1 §5, §8; notebook RMSNorm section.
- **✎ Corrected:**
  - "RMSNorm outputs are always zero-mean" → false: output mean = μ/RMS (0.85 for [1, 2, 3, 6]).
  - "Downstream biases absorb the shift" → LLaMA has no linear biases.
  - LayerNorm "dependency chain bottleneck" → one-pass kernels exist; the speed-up is modest in LLMs.
  - "7168 in LLaMA 3" → LLaMA-3-8B is 4,096 (7,168 is DeepSeek-V3).
- **✦ Added:** RMS² = σ² + μ² calculator, Gemma (1 + g) convention, FP32 upcast.

### Group and Instance Normalization — `foundations/normalization/group-instance-norm`
- **Merged:** Chapter_1 §3–4. **✦ Added:** StyleGAN/AdaIN references, verified equivalence code.

### Pre-LN vs Post-LN — `foundations/normalization/pre-ln-vs-post-ln`
- **Merged:** `re/Normalization/Appendix.md`; Chapter_1 §2; notebook pre-norm section; `Issues_and_Debugging/03_architecture.md` §C4.
- **⚖ Resolved conflict:** "Pre-LN works without warmup" (appendix, notebook) vs "Pre-LN has a performance-ceiling cost" (debugging): both partly true (Xiong et al., 2020; Liu et al., 2020); LLM recipes still use warmup.
- **✦ Added:** measured gradient-flow experiment (Post-LN last layer 5.6× first), final-norm requirement, DeepNorm / sandwich norm (Gemma 2/3) / QK-norm.

### Bias–Variance Trade-off — `foundations/regularization/bias-variance`
- **Merged:** `re/Regularization/Chapter_1.md` intro, §1, §9.
- **✦ Added:** formal decomposition, double descent (Belkin 2019, Nakkiran 2019), verified polynomial simulation (degree-9 variance ≈ 160× degree-1 at x = 0.95).

### L1, L2 and Elastic Net — `foundations/regularization/l1-l2-elastic-net`
- **Merged:** Regularization §2–4, §8–9.
- **✎ Corrected:** "Elastic Net is sklearn's default regularizer" → LogisticRegression defaults to L2; LinearRegression has none.
- **✦ Added:** soft-threshold vs shrink plot, verified sparsity experiment (Lasso zeroes 44/50), ½-factor note.

### Dropout — `foundations/regularization/dropout`
- **Merged:** Regularization §5–6, §9; Issues §D3.
- **↻ Updated practice:** large LLM pretraining often uses dropout 0 (Pythia, OLMo); lora_dropout 0.05–0.1 in fine-tuning.
- **✦ Added:** expectation/variance calculator (verified), MC dropout note.

### Early Stopping — `foundations/regularization/early-stopping`
- **Merged:** Regularization §7; `LLM_Training/Chapter_08/lesson_05.md` §1. **✦ Added:** λ ≈ 1/(ηt) connection, HF Trainer settings.

### Overfitting and Underfitting — `foundations/regularization/overfitting-underfitting`
- **Merged:** Issues §D1, §D2, §C5, §C6; `Fine_Tuning/8_Model_Evaluation/Lesson_8_5.md` failure mode 1; Regularization §1 diagnosis table, §8.
- **✦ Added:** interactive triage tree, curve-shape plot.

### Site fixes found during QA (this round)
- React hydration error on pages with numbers ≥ 100,000: Node's en-IN locale formats "1,00,000" while the browser shows "100,000". All number formatting is now pinned to en-US.
- Registry text encoding: the helper script now reads UTF-8 explicitly (one title had been garbled and was repaired).

## NLP foundations

### One-Hot, Bag of Words and TF-IDF — `nlp/text-representation/bow-tfidf`
- **Merged:** `llm_basic/01_bow_tfidf.ipynb`.
- **✎ Corrected:** a high IDF means high *weight*, not "high penalisation".
- **✦ Added:** BM25 and hybrid retrieval, sklearn conventions (verified numbers), corpus → TF-IDF step-through, TF-IDF calculator.

### Word2Vec — `nlp/text-representation/word2vec`
- **Merged:** `llm_basic/02_word2vec.ipynb` (+ skipgram/cbow figures).
- **✎ Corrected:** broken CBOW-vs-skip-gram table row; the numerical trace completed (target-vector update and loss 2.15, verified).
- **✦ Added:** subsampling, hierarchical softmax, PMI factorisation view (Levy & Goldberg 2014), analogy-exclusion caveat (Nissim et al. 2020), noise-distribution calculator.

### GloVe — `nlp/text-representation/glove`
- **Merged:** `llm_basic/03_glove_fasttext.ipynb` §1, Q1/Q2/Q5.
- **✎ Corrected:** the worked co-occurrence matrix (recounted); ratio notation (P(solid|ice)/P(solid|steam)); "batch training" → AdaGrad SGD over non-zero entries.
- **✦ Added:** weighting-function plot, the "similar when tuned" result (Levy et al. 2015).

### FastText — `nlp/text-representation/fasttext`
- **Merged:** `03_glove_fasttext.ipynb` §2, Q3/Q4.
- **✎ Corrected:** n-gram listing (missing `>` markers).
- **⚖ Resolved conflict:** sum (paper) vs average (notebook) of n-gram vectors.
- **❓ Verify:** my statement that the official fastText implementation averages n-gram vectors during training is from memory of its source code; check `Model::computeHidden` if it matters to you.

### Subword Tokenization — `nlp/tokenization/subword-tokenization`
- **Merged:** `llm_basic/03_tokenisation.ipynb` (all); `LLM_Training/Chapter_05/lesson_02.md` §2 (domain fertility); `Chapter_05/lesson_08.md` §2 (cross-lingual fertility, whitespace caveat); `Issues_and_Debugging/02_data.md` §B6 (tokenization issues, diagnosis flowchart, fixes, misdiagnosis trap).
- **✎ Corrected:**
  - LLaMA-1/2 use SentencePiece **BPE**, not Unigram; LLaMA-3 uses a 128K tiktoken BPE.
  - Unigram prunes tokens whose removal *increases* the loss least.
  - At inference, BPE replays merges in learned order (rank), not by recomputed frequency.
  - SentencePiece is a library (BPE or Unigram), not a third algorithm.
- **⚖ Resolved conflict:** Turkish fertility (~2.5 vs ~4–5): measured 3.89 / 2.78 / 1.67 for gpt2 / cl100k / o200k.
- **✦ Added:** measured fertility table for 4 languages × 3 tokenizers; interactive BPE trainer; vocabulary-cost calculator (LLaMA-3-8B embeddings ≈ 13% of parameters); real tokenization of numbers and drug names.

### BERT — `nlp/encoder-models/bert`
- **Merged:** `05_bert_and_sbert.ipynb` § BERT problems 1–5; `05_deBerta.ipynb` § BERT recap.
- **✦ Added:** architecture, MLM 80/10/10 recipe, NSP and RoBERTa, parameter count (109.5M, verified), SBERT-paper STS numbers for raw BERT, bidirectional vs causal mask view.
- **❓ Verify:** the expected cosine range for the two "bank" vectors (0.5–0.7) is from experience, not a run (bert-base was not cached locally).

### Sentence-BERT — `nlp/encoder-models/sentence-bert`
- **Merged:** `05_bert_and_sbert.ipynb` § SBERT (siamese, pooling, worked triplet pass, three losses, comparison tables).
- **✎ Corrected:**
  - InfoNCE worked example: e^15.6 = 5,956,538; the losses are 0.00002 (sim 0.78) and 0.0063 (sim 0.5), not 0.013 and 0.006.
  - Gradient-sign interpretation in the triplet backward pass.
  - "~25× faster": the paper's figure is 65 h vs 5 s (~47,000×).
  - The original SBERT paper used a classification objective on NLI (plus regression); triplet loss only for one dataset.
- **✦ Added:** bi- vs cross-encoder retrieve-then-rerank; real all-MiniLM-L6-v2 run (0.585 / −0.025); temperature plot; cost calculator; padding-mask Break-it.

### DeBERTa — `nlp/encoder-models/deberta`
- **Merged:** `05_deBerta.ipynb` (motivation, entanglement, relative-position problem, detective analogy, attention recap). The notebook's later sections were images/empty cells.
- **✦ Added (from the papers):** full disentangled attention (c2c, c2p, p2c, why p2p is dropped, √(3d)), clipped δ(i,j), EMD and the store/mall example, DeBERTa-v3 (RTD + GDES), results; runnable NumPy implementation (verified).
- **❓ Verify:** EMD implementation detail (two shared-weight layers).

**Archived:** `llm_basic/01_bow_tfidf`, `02_word2vec`, `03_glove_fasttext`, `03_tokenisation`, `05_bert_and_sbert`, `05_deBerta` (.ipynb) → `archive/llm_basic/`. Images in `llm_basic/assets/` stay in the inbox until every notebook that uses them is merged.

## Transformers — attention

### Scaled Dot-Product Attention — `transformers/attention/scaled-dot-product-attention` (demo page rewritten)
- **Merged:** existing demo page (kept its visuals, StepAnimation, CodeRunner, exercise); `re/.../kv_cache_reduce/Lesson_1_1.md` (all); `llm_basic/04_attention.ipynb` § Self-Attention, § Time Complexity.
- **✎ Corrected:** additive attention beats *unscaled* dot-product attention for *large* d_k (not "when d_k is small"); a slip in the variance derivation (E[qᵢ²] = Var + mean²).
- **✦ Added:** FLOP calculator showing the N² term equals the rest of a layer at N = 6d (verified); RNN comparison table; Practice. Flashcards, the old Connections/References sections and the MHA/masking/cross-attention detail moved to their own pages.

### Attention Masking — `transformers/attention/attention-masking`
- **Merged:** `Lesson_1_2.md` (all); `04_attention.ipynb` § Masked Attention.
- **✎ Corrected (verified in PyTorch 2.12):** the lesson's combined-mask code `pad.float() * -inf` yields NaN for real tokens; a fully −∞ row gives NaN (not "handled correctly").
- **⚖ Resolved conflict:** masking after softmax — equivalent if renormalised, wrong if not (old demo page vs lesson).
- **✦ Added:** opposite boolean conventions of `F.scaled_dot_product_attention` (True = attend) and `nn.MultiheadAttention` (True = block), verified; left padding and prefix-LM patterns in a mask explorer; KV-cache mask gotcha.

### Multi-Head Attention — `transformers/attention/multi-head-attention`
- **Merged:** `Lesson_1_3.md` (all); `04_attention.ipynb` § MHA; demo page's MHA section and `multi_head.py` runner.
- **✎ Corrected:** MHA's KV cache is not "h× a single head" (h·d_k = d_model); MQA was motivated by decoding memory bandwidth, not head redundancy.
- **⚖ Resolved conflict:** whether heads stay "siloed" without W_O.
- **✦ Added:** calculator (params, 68.7 GB score tensor, KV/token); Voita pruning numbers; PyTorch module using SDPA.

### Cross-Attention — `transformers/attention/cross-attention`
- **Merged:** `Lesson_2_1.md` (all); `04_attention.ipynb` § Cross-Attention.
- **✎ Corrected:** the translation example used scores as weights (recomputed).
- **⚖ Resolved conflicts:** "no mask" vs "padding mask"; whether encoder K/V are cached (they are, per layer).
- **✦ Added:** cross-attention in diffusion U-Nets, Flamingo / LLaMA-3.2-Vision, Perceiver resamplers; cross-cache calculator (Whisper-large shape ≈ 246 MB); alignment heatmaps.
- Removed "Claude" from the lesson's list of decoder-only models (architecture not public).

### Attention Collapse — `transformers/attention/attention-collapse`
- **Merged:** `Issues_and_Debugging/03_architecture.md` §C2; `08_debugging.md` Scenario 7.
- **⚖ Resolved conflict / ✎ Corrected (measured on all-MiniLM-L6-v2):** first-token attention is usually an attention sink (0.57–0.62 of weight on [CLS] in layers 1–4 of a healthy model); "same pattern across inputs" alone is not conclusive (layer-0 head 2 is a perfect previous-token head with entropy 0.00) — added an ablation step.
- **✦ Added:** entropy collapse and attention-logit growth (Zhai 2023, Dehghani 2023, Wortsman 2023), QK-norm, σReparam, soft-capping, rank collapse, monitoring code, entropy plot.

**Archived:** `re/Attention_and_Position/kv_cache_reduce/Lesson_1_1, 1_2, 1_3, 2_1` → `archive/re/Attention_and_Position/kv_cache_reduce/`.

## Transformers — positional encoding

### Why Positional Encoding — `transformers/position/positional-encoding`
- **Merged:** `re/.../positional_encodings/Lesson_1.md`; README (timeline, comparison table); `04_positional_embedding.ipynb` intro.
- **✎ Corrected:** self-attention is permutation-*equivariant* (outputs permute, not identical); the agreement example ("…is lost", not "are"); "useless without PE" does not hold for causal decoders (NoPE; verified that the causal mask breaks equivariance).

### Sinusoidal PE — `transformers/position/sinusoidal-pe`
- **Merged:** `Lesson_2.md`; notebook sinusoidal sections (all similarity tables, the 58,470 period and the 1.1e-16 shift check re-verified exactly).
- **⚖ Resolved conflict:** uniqueness "always" (notebook) vs "up to the longest period" (lesson).
- **✦ Added:** PE(a)·PE(b) = Σcos((a−b)ω) identity, similarity-vs-base plot, heatmap, layout gotchas.

### Learned Absolute PE — `transformers/position/learned-pe`
- **Merged:** `Lesson_3.md`; notebook learnable section.
- **✎ Corrected:** "128K × 4096 ≈ 500M ≈ a 3B model" (537M ≈ 6% of an 8B model).
- **✦ Added:** measured row similarities of a real 512-row table (position 0 special; distance-100 similarity +0.27 vs −0.34), the actual out-of-range error, Longformer copy / ViT interpolation extension.

### Relative Position Bias — `transformers/position/relative-position-bias`
- **Merged:** `Lesson_4.md`.
- **✎ Corrected (verified against Hugging Face `T5Attention`):** encoder bucket split (16 per direction, 8 exact); T5 biases are per head and shared across layers (not across heads, not recomputed per layer); Shaw shares relative embeddings across heads; the broken einsum.
- **✦ Added:** bucket heatmap (encoder and decoder), worked bucket calculation.

### ALiBi — `transformers/position/alibi`
- **Merged:** `Lesson_5.md`; `04_attention.ipynb` § ALiBi.
- **✎ Corrected:** bias-matrix orientation; "RoPE has higher compute overhead".
- **↻ Updated:** FlashAttention-2 supports ALiBi natively since v2.4.
- **⚖ Resolved conflict:** "scales seamlessly to 8K+" vs "degrades gradually": perplexity extrapolates, long-range retrieval does not.
- **✦ Added:** slope/reach table (verified), weight-vs-distance plot, m·j shortcut, MPT-StoryWriter.

### RoPE — `transformers/position/rope`
- **Merged:** `Lesson_6.md`; notebook § RoPE limitations; `LLM_Training/01_PreTraining/lesson_05.md` §1–2.
- **✎ Corrected:** failure past L comes from slow pairs with wavelength > L (18 of 64 for LLaMA-2), not fast-pair aliasing; RoPE *can* be combined with linear attention (RoFormer §3.3).
- **✦ Added:** interactive rotation, verified relative property and norm preservation, decay plot vs base, interleaved vs rotate-half gotcha, FP32 angles, position_ids.

### RoPE Extensions — `transformers/position/rope-extensions`
- **Merged:** `Lesson_7.md`; notebook § RoPE Extensions; `lesson_05.md` §3–7, takeaways, self-check; `Issues_and_Debugging/03_architecture.md` §C3.
- **⚖ Resolved conflict:** "high-frequency dims are the root cause" vs "dim 127 is the one that aliases" (both in the same lesson): low-frequency.
- **✎ Corrected:** YaRN zone boundaries (L/32 and L, not L and L'); the notebook's ramp formula; temperature direction (logits × (0.1 ln s + 1)², sharpening); LLaMA-3 vs LLaMA-3.1 (128K via continued pretraining + "llama3" scaling); Mistral v0.2 (base 1e6, no sliding window, not NTK); slowest period for base 5e5, d = 256 is ≈ 2.8M.
- **✦ Added:** computed per-pair scale curves (PI / NTK / YaRN), worked table, dynamic NTK, LongRoPE details, `rope_scaling` in production, Break-it on long-context data.

**Archived:** `re/Attention_and_Position/positional_encodings/` (all 7 lessons + README) → `archive/re/Attention_and_Position/positional_encodings/`; `llm_basic/04_positional_embedding.ipynb`; `LLM_Training/01_PreTraining/lesson_05.md`.

## Transformers — efficient attention

### KV Cache — `transformers/efficient-attention/kv-cache`
- **Merged:** `re/.../kv_cache_reduce/Lesson_2_2.md` (all); `Fine_Tuning/11_Inference_Optimization/Lesson_11_2.md` §1–3 (problem, memory cost, GQA); `04_attention.ipynb` § KV Cache.
- **✎ Corrected:** LLaMA-2-70B uses GQA (8 KV heads): 320 KB/token, not 2 MB (≈ 122K tokens in 40 GB, not 20K); K/V are cacheable because of the causal mask, not because they "depend only on the token's own embedding"; per-step cost with a cache is O(d² + t·d), not O(d), and total attention work stays O(N²d).
- **✦ Added:** decode arithmetic intensity (~1 FLOP/byte vs A100 ridge ~156), model size table (verified), MLA comparison (2.3 GB vs 131 GB), techniques table, cache class, Break-it.
- PagedAttention and the rest of `Lesson_11_2.md` stay in the inbox for the inference pages.

### MQA & GQA — `transformers/efficient-attention/mqa-gqa`
- **Merged:** `Lesson_2_3.md` (all); `Lesson_11_2.md` § GQA; `04_attention.ipynb` § MQA, § GQA, § Key sharing via matrix expansion, § Combined KV projection, § Low-rank factorisation, § Interview preparation (general attention Q&A moved to the SDPA page's practice).
- **✎ Corrected:** "4 MB per token per layer" is across all 61 layers (64 KB per layer); LLaMA-2-7B at 4K is 2 GB, not 0.5 GB; the notebook's "score matrix ≈ 2 GB per layer" is per head, and MQA/GQA/MLA reduce the KV cache, not the N² score matrix.
- **✦ Added:** verified `enable_gqa=True` ≡ `repeat_interleave`, tensor-parallel note, cache calculator.

### MLA — `transformers/efficient-attention/multi-head-latent-attention`
- **Merged:** `Lesson_3_1.md` (all); `04_attention.ipynb` § MLA, § Query compression, § Inference trick, § RoPE incompatibility, § Decoupled RoPE.
- **⚖ Resolved conflict:** cached size 512 (lesson) vs 576 (notebook): 512 latent + 64 shared RoPE key.
- **✎ Corrected:** the 93.3% reduction is vs DeepSeek 67B; k^R is shared (not d_r × h); W^QR acts on the compressed query per head; absorption is not "zero extra cost" (MQA-like with 576-dim heads).
- **↻ Updated:** FlashMLA kernels (2025); GQA/MHA → MLA conversion papers (TransMLA, MHA2MLA, 2025).
- **✦ Added:** numerical check of absorption with decoupled RoPE; cache calculator.

### FlashAttention — `transformers/efficient-attention/flash-attention`
- **Merged:** `Lesson_3_2.md` (all); `Fine_Tuning/11_Inference_Optimization/Lesson_11_6.md` (all); `04_attention.ipynb` § Flash Attention (hierarchy, parallel execution, online softmax proof and walkthrough, positional embeddings, FA1/2/3).
- **⚖ Resolved conflict:** IO "O(N·d)" vs "O(N²d²/M)" (the theorem's Θ(N²d²/M) is right; extra memory is O(N)).
- **✎ Corrected:** "bitwise identical" (exact math, rounding differs); "HBM traffic drops to O(N)" (inference lesson).
- **❓ Needs verification:** the inference lesson's speed/memory table (8–12×, ~15× at 32K, ~18 GB vs ~2 GB) does not match the papers or the arithmetic; replaced with published figures.
- **✦ Added:** verified tiled implementation (3e-16 error), stepper for the worked example, FA2 sequence parallelism and causal tile skipping, FA3 ping-pong and incoherent FP8, Flash-Decoding merge rule, memory calculator, SDPA fallback gotcha.

**Site fix:** `fix-frontmatter.py` now single-quotes every `tex:` value (": " inside LaTeX broke YAML twice); markdown tables and Stepper grids scroll inside their own box on phones (fixed a 426 px overflow).

**Archived:** `kv_cache_reduce/Lesson_2_2, 2_3, 3_1, 3_2`; `Fine_Tuning/11_Inference_Optimization/Lesson_11_6.md`.

## Transformers — long-context attention

### Sliding-Window Attention — `transformers/long-context-attention/sliding-window-attention`
- **Merged:** `06_llm_architecture_comparision.ipynb` § Sliding Window Attention and Rolling Buffer KV Cache (Parts 1–3, limitations); `Lesson_2_2.md` § Sliding window; `linear_time_complexity/04_lesson.md` §2.
- **⚖ Resolved conflict:** window of W vs W+1 tokens (reference code vs Hugging Face).
- **✦ Added:** Gemma 2 / Gemma 3 / gpt-oss local–global interleaving, Mistral v0.2 dropping SWA, mask explorer, cache calculator (8× at 32K verified).

### Sparse Attention & BigBird — `transformers/long-context-attention/sparse-attention`
- **Merged:** `Lesson_3_3.md` § problem, § patterns, § BigBird, § the gap, § comparison.
- **✦ Added:** Sparse Transformer (strided, O(N√N), used in GPT-3), BigBird blocks and Turing completeness, Reformer, pattern explorer.

### Longformer — `transformers/long-context-attention/longformer`
- **Merged:** `linear_time_complexity/04_lesson.md` (all, incl. interview Qs); `Lesson_3_3.md` § Longformer.
- **✦ Added:** RoBERTa initialisation by copying position embeddings, LED, global_attention_mask, receptive-field calculation.

### DeepSeek Sparse Attention — `transformers/long-context-attention/deepseek-sparse-attention`
- **Merged:** `Lesson_3_3.md` § NSA, § Hadamard, § results, § training; `04_attention.ipynb` § DSA, § lightning indexer, § partial RoPE, § 8-bit, § rotation, § indexer training.
- **✎ Corrected:** NSA vs DSA conflated in the lesson (dense warm-up and Hadamard/FP8 belong to DSA in V3.2); NSA compression is a learned MLP over overlapping blocks, selection reuses compressed scores and top-k is not differentiable; the notebook's 4-D Hadamard example does not show a benefit (verified) — replaced with a 128-dim measurement (4.1× lower 8-bit dot-product error).
- **❓ Needs verification:** "2–3× faster, 30–40% memory" (both sources) — not found in the papers; paper figures given instead.

### Attention Sinks & StreamingLLM — `transformers/long-context-attention/attention-sinks`
- **Merged:** `Lesson_3_3.md` § Attention sinks / StreamingLLM / limitation 4; `Lesson_2_2.md` § KV eviction; `Lesson_1_2.md` interview note on sinks.
- **✦ Added:** cache-position re-indexing, learned sink token, sink logits (gpt-oss, "off-by-one" softmax), massive activations, measured sink share in MiniLM.

### Linear Attention — `transformers/long-context-attention/linear-attention`
- **Merged:** `linear_time_complexity/01_lesson.md` (all).
- **✎ Corrected:** softmax decoding with a KV cache is O(t) per step, not "recompute from scratch".
- **↻ Updated:** gated / delta-rule linear attention in 2024–25 hybrids (Mamba-2, Gated DeltaNet, MiniMax-01, Qwen3-Next); recall limitation (Zoology).
- **✦ Added:** numerical check of both identities and the recurrence; cost calculator.

### Performer — `transformers/long-context-attention/performer`
- **Merged:** `linear_time_complexity/02_lesson.md` (all).
- **✎ Corrected:** positive random features estimate exp(q·k) directly (no Gaussian correction scalars).
- **✦ Added:** measured variance table (trig vs positive, ± orthogonal), d^(-1/4) scaling, LRA context.

### Linformer — `transformers/long-context-attention/linformer`
- **Merged:** `linear_time_complexity/03_lesson.md` (all).
- **✦ Added:** measured singular-value energy of real attention heads (late layers low-rank; a full-rank previous-token head), fixed-length constraint, projection sharing.

**Archived:** `kv_cache_reduce/Lesson_3_3.md` and `index.md` (folder now empty and removed from the inbox); `linear_time_complexity/` (all 4 lessons); `llm_basic/04_attention.ipynb`.

## Transformers — architectures

### Transformer — `transformers/architecture/transformer` (stub rewritten)
- **Merged:** existing stub; `LLM_Training/Chapter_03/lesson_01.md` (all: pipeline, embeddings, causal attention example, FFN, residuals, backward pass, encoder vs decoder); `04_tranformer.ipynb` (reading links → references).
- **✎ Corrected:** the √d embedding scaling is tied to additive sinusoids, not RoPE; "the only difference is the causal mask" holds for encoder vs decoder-only blocks (encoder–decoder decoders add cross-attention).
- **⚖ Nuance (measured):** without residuals but with per-block LayerNorm, gradients at initialisation did not vanish (0.70 vs 2.63 at layer 1 of 48); the page explains the fuller role of residuals.
- **✦ Added:** 12Ld² parameter count (LLaMA-2-7B 6.70B vs 6.74B official; GPT-2 124M), training FLOPs, post-LN vs pre-LN, causal-softmax stepper (verified).

### Architecture Families — `transformers/architecture/architecture-families`
- **Merged:** `01_PreTraining/lesson_03.md` §1–3, §5; `lesson_06.md` (all). §4 (span corruption) stays in the inbox for the pretraining-objectives page.
- **✎ Corrected:** encoder–decoder's inference saving is not "decoder-only reprocesses the input" (prefill + KV cache) but half the parameters per token and bidirectional input encoding.
- **✦ Added:** mask explorer, decision tree diagram, constraint table.

### LLaMA & Mistral — `transformers/architecture/llama-mistral`
- **Merged:** `06_llm_architecture_comparision.ipynb` § Llama Architecture and § Mistral and MoE (two comparison figures, redrawn as a diagram — not embedded because they are third-party video screenshots including the presenter).
- **✎ Corrected:** the figure implies GQA for all LLaMA models (LLaMA-1 and LLaMA-2-7B/13B use MHA).
- **✦ Added:** model-by-model specification table, FFN-size rounding (verified 11,008 / 13,824), LLaMA block code.

### Mixture of Experts — `transformers/architecture/mixture-of-experts`
- **Merged:** `06_llm_architecture_comparision.ipynb` § MoE core concepts (routing, collapse, aux loss, capacity and overflow with hand calculation, sparse vs active); `01_PreTraining/lesson_04.md` (all, incl. self-check); `Fine_Tuning/5_Training_Objectives/Lesson_5_7` § MoE bridge.
- **✎ Corrected:** router softmax example (0.73, not 0.63; sums to 1); top-1 routing works (Switch Transformer).
- **⚖ Resolved conflict:** "13B cost at 46B quality" vs "between 13B and 46B dense".
- **✦ Added:** aux-loss floor of 1 (answers the lesson's self-check), z-loss, noisy top-k, DeepSeek bias balancing, fine-grained/shared experts, dropless kernels, Mixtral parameter calculator (46.7B / 12.9B verified), Break-it.

**Archived:** `LLM_Training/Chapter_03/lesson_01.md`; `01_PreTraining/lesson_04.md`, `lesson_06.md`; `llm_basic/04_tranformer.ipynb`, `06_llm_architecture_comparision.ipynb` and `llm_basic/assets/` (every llm_basic notebook is now archived).

**Transformers area complete: 29 pages.**

## Pretraining — objectives

### Causal Language Modelling — `pretraining/objectives/causal-language-modeling`
- **Merged:** `LLM_Training/01_PreTraining/lesson_01.md` (all); `lesson_07.md` (interview lab: rebuilt answer → Explain-it, follow-ups → Grill).
- **✎ Corrected:** the loss worked example (softmax values summed to 0.71; P(sat) = 0.482, loss 0.73, perplexity 2.07).
- **✦ Added:** measured init loss (10.47 for 32K), per-token vs per-micro-batch averaging pitfall (verified 3.0 vs 1.04), document masks, FIM / multi-token prediction, missing-shift Break-it, double-shift gotcha.

### Exposure Bias — `pretraining/objectives/exposure-bias`
- **Merged:** `Issues_and_Debugging/05_llm_transformer.md` §E1; `lesson_01.md` §3.
- **⚖ Resolved conflict:** scheduled sampling as a fix (debugging notes) vs "don't use it for LLMs" (lesson).
- **✦ Added:** compounding-error model, self-recovery (He et al. 2021) and degeneration (Holtzman et al. 2020) evidence, on-policy post-training as mitigation.

### Masked Language Modelling — `pretraining/objectives/masked-language-modeling`
- **Merged:** `lesson_02.md` (all).
- **✎ Clarified:** the topic-shortcut explanation of NSP comes from ALBERT; RoBERTa supplied the ablation.
- **✦ Added:** dynamic masking, ELECTRA compute figures, masking simulation (12% / 13.5% / 15%).

### Span Corruption — `pretraining/objectives/span-corruption`
- **Merged:** `lesson_03.md` §4.
- **✦ Added:** 15% rate and mean span 3, target-length arithmetic, code, UL2/U-PaLM.

**Archived:** `01_PreTraining/lesson_01, 02, 03, 07` (the 01_PreTraining folder is now empty).

## Pretraining — scaling & systems

### Long-Context Training — `pretraining/scaling/long-context-training`
- **Merged:** `01_PreTraining/lesson_05.md` §1, §7 (already archived with the RoPE pages); `Issues_and_Debugging/02_data.md` §B7.
- **✦ Added:** staged extension (LLaMA-3.1), 1–5B-token result (Fu et al.), lost in the middle, attention-share formula N/(N+6d).

### Scaling Laws — `pretraining/scaling/scaling-laws`
- **Merged:** `LLM_Training/Chapter_03/lesson_07.md` (all); `Fine_Tuning/5_Training_Objectives/Lesson_5_7` § Scale law basis.
- **✎ Corrected:** "no diminishing returns" (power laws are diminishing by construction).
- **↻ Updated:** additional causes of the Kaplan/Chinchilla gap (Porian et al. 2024).
- **✦ Added (verified):** the published Chinchilla Approach-3 constants imply 74–93 tokens/param; corrected fit (Besiroglu et al. 2024) gives ≈ 19; iso-compute plot; sizing calculator; LLaMA-3-8B over-training arithmetic.

### Training Memory Budget — `pretraining/systems/training-memory-budget` (core missing concept)
- **Merged:** `Fine_Tuning/3_PEFT_Methods/Lesson_3_1.md` § Memory math of full fine-tuning; `Chapter_03/lesson_03.md` §1; `Supp_Floating_Point_Formats.md` § Memory implications.
- **✎ Corrected:** the PEFT lesson's 18 bytes/param ≠ 112 GB (it is 126 GB; 112 GB = 16 bytes); the supplement's "mixed precision ≈ 70 GB".
- **✦ Added:** Korthikanti activation formula with LLaMA-7B numbers (104 / 18 / 1.1 GB), calculator, long-sequence OOM Break-it.

### Distributed Training — `pretraining/systems/distributed-training`
- **Merged:** `Chapter_03/lesson_03.md` §1–4, §6–7; `Issues_and_Debugging/07_infra.md` §G1.
- **✦ Added:** bubble formula (verified), Megatron TP pattern, sequence/context/expert parallelism, LLaMA-3 4D layout, 70B placement example.

### ZeRO & FSDP — `pretraining/systems/zero-fsdp`
- **Merged:** `Chapter_03/lesson_03.md` §5.
- **✦ Added:** per-stage memory formulas (matches the ZeRO paper's 120/31.4/16.6/1.9 GB), communication volumes, offload, FSDP code.

### Gradient Accumulation — `pretraining/systems/gradient-accumulation`
- **Merged:** `Chapter_03/lesson_04.md` §1–2, §5.
- **✎ Qualified:** "mathematically identical" holds only with equal token counts per micro-batch (measured cosine 0.98 otherwise); forgetting /k measured at exactly 8×.

### Gradient Checkpointing — `pretraining/systems/gradient-checkpointing`
- **Merged:** `Chapter_03/lesson_04.md` §1, §3–5.
- **✦ Added:** 4/3 FLOP argument, memory numbers, √L checkpointing, selective recomputation.

**Site fix:** `fix-frontmatter.py` now quotes list items that merely start with a quote character.

**Archived:** `LLM_Training/Chapter_03/lesson_03, 04, 07`.

## Pretraining — hyperparameters

### Pretraining Hyperparameters — `pretraining/hyperparameters/pretraining-hyperparameters`
- **Merged:** `Chapter_04/lesson_01.md` §1–5; `lesson_02.md` (all); `Chapter_10/lesson_04.md` §1.
- **✎ Corrected:** AdamW weight decay described as "an L2 penalty added to the loss"; the worked AdamW step treated β2 = 0.999 bias correction as negligible at t = 100 (0.095; update 1.6e-4 not 5.0e-4).
- **✦ Added:** stability argument for β2 = 0.95 (lagging v → overshoot), LLaMA/GPT-3 configs, no-decay parameter groups, run-shape calculator.

### Hyperparameter Search — `pretraining/hyperparameters/hyperparameter-search`
- **Merged:** `Chapter_04/lesson_03.md` (all); `Chapter_10/lesson_01.md` (all).
- **✦ Added:** successive-halving budget arithmetic (108 vs 729 units), EI formula, grid-vs-random simulation.

### μP — `pretraining/hyperparameters/mu-p`
- **Merged:** `Chapter_04/lesson_04.md` (all); `Chapter_10/lesson_02.md` §2.
- **✦ Added (measured):** SP vs μP width experiment (optimal LR drifts 18× under SP, < 2× under μP; wider μP model best); the μP-for-Adam rule table; μTransfer GPT-3 6.7B result; depth caveats.

### Tuning Workflow — `pretraining/hyperparameters/tuning-workflow`
- **Merged:** `Chapter_04/lesson_05.md`, `lesson_07.md` (interview lab → Explain-it); `Chapter_10/lesson_02.md` §1, §3–6, `lesson_03.md`, `lesson_04.md` §2–5, `lesson_05.md`, `lesson_06.md` (interview lab → Grill).
- **❓ Verify:** the notes' LR-vs-size curve example extrapolates to 6.7e-5 at 7B vs LLaMA's 3e-4 — flagged as an extrapolation risk.
- `Chapter_04/lesson_06.md` was already merged into the AdamW and LR-schedule pages.

**Site fix (Run-it):** Run-its execute in Pyodide, which has no PyTorch. Rewrote 9 torch Run-its in numpy (label smoothing, batch/group/layer/RMS norm, AdamW, weight init, gradient accumulation; answers re-verified, weight-init answer 0.79 → 0.67); Pyodide now loads imported packages (scipy, scikit-learn) on demand; snippets that import torch/transformers/tiktoken show a "run locally" notice (Pre-LN vs Post-LN keeps its torch code for that reason).

**Archived:** all of `LLM_Training/Chapter_04/` and `LLM_Training/Chapter_10/`.

## Pretraining — diagnostics

### Reading Loss Curves — `pretraining/diagnostics/loss-curves`
- **Merged:** `Chapter_03/lesson_08.md` (all); `Chapter_08/lesson_06.md` (all); `Fine_Tuning/8_Model_Evaluation/Lesson_8_1` § Healthy learning curve, § Loss vs format compliance.
- **✎ Nuanced:** "spike with normal gradient norm ⇒ schedule issue" — Adam can take large steps without a global-norm spike; look at preceding steps and per-layer norms.
- **✦ Added:** illustrative train/val plot, logging code, early-stopping Run-it.

### Training Instability — `pretraining/diagnostics/training-instability`
- **Merged:** `Chapter_03/lesson_09.md` (all); `Issues_and_Debugging/05_llm_transformer.md` §E2; `08_debugging.md` Scenario 2; `Chapter_03/lesson_10.md` (lab — its five-layer "how do you train" answer was added to the Transformer page's Grill).
- **⚖ Resolved conflict:** inspect the batch first (debugging) vs data as last resort (lesson): inspecting is cheap, blaming without evidence comes last.
- **✦ Added:** PaLM restart-and-skip, OPT logbook, Adam second-moment lag, QK-norm/z-loss, remedy table, Break-it.

**Archived:** `Chapter_03/lesson_08, 09, 10`; `Chapter_08/lesson_06.md`.

**Pretraining area complete: 17 pages.**
- Also archived `Chapter_03/lesson_02, 05, 06` (merged earlier into mixed-precision, floating-point formats, LR schedules and batch-size pages; the Chapter_03 inbox folder is now empty).

## Fine-tuning — foundations (2026-12-02)

| Page | Sources merged | Marks |
|---|---|---|
| fine-tuning/foundations/full-fine-tuning | LT Ch7 L2 §1–2, §5; FT Lesson_3_1 opening | ✎ 18 → 16 bytes/param (126 → 112 GB); ✦ LoRA learns less / forgets less (Biderman 2024) |
| fine-tuning/foundations/catastrophic-forgetting | FT Lesson_3_1 §Second Problem; LT Ch7 L2 §3–4; FT Lesson_8_5 FM2; I&D 04 §D5; I&D 08 Scenario 4 | ✎ "frozen base weights cannot forget" → PEFT reduces, not prevents; ❓ 30–50% general-data replay ratio; ✦ L2-SP/EWC/KL, WiSE-FT; numpy replay demo (23.8 → 14.2 → 5.5) |
| fine-tuning/foundations/fine-tuning-decision-framework | LT Ch5 L1, L11, L12; LT Ch7 L9, L10 | ✎ "gradients never flow through quantized weights" (they flow through, are not applied) |
| fine-tuning/foundations/capability-gap-diagnosis | LT Ch5 L2 (§1, §3–5), L3 | ✦ IFEval-style verifiable constraints |

Archived: LT Chapter_05 lessons 01, 02, 03, 11, 12; LT Chapter_07 lessons 02, 09, 10.
Still in inbox (partly merged): FT Lesson_3_1 (PEFT sections → peft-overview), FT Lesson_8_5 (other failure modes → triage / alignment), I&D 04 and 08 (other sections).

## Fine-tuning — PEFT (2026-12-02)

| Page | Sources merged | Marks |
|---|---|---|
| fine-tuning/peft/peft-overview | FT 3.1 (PEFT sections), 3.7; LT Ch7 L6 §1, §5 | ✎ 18 B/param ≠ 112 GB; ✎ LoRA r16 q,v = 8.4M (not ~20M); ✎ 70B BF16 ≈ 138 GB; ↻ multi-task serving → multi-LoRA (vLLM, S-LoRA, Punica, LoRAX); ❓ quality-vs-full-FT percentages |
| fine-tuning/peft/adapter-tuning | FT 3.2; LT Ch7 L6 §3 | ✎ placement inside residual branch; ✎ latency +20–30% at batch 1, +2–3% at batch 32 (Hu et al. Table 1); ↻ "impossible with LoRA" → multi-LoRA |
| fine-tuning/peft/prompt-tuning | FT 3.3 (prompt) | ✎ not an API-only technique; ✦ vocab init, P-tuning v2 |
| fine-tuning/peft/prefix-tuning | FT 3.3 (prefix); LT Ch7 L6 §2 | ✎ works on GPT-2 Medium (not "needs 1B+"); ✦ interpolation view (verified 1e-16), MLP reparameterisation |
| fine-tuning/peft/lora | FT 3.4; LT Ch7 L4; LT Ch8 L1 | ✎ A=B=0 is a dead adapter (not symmetry); ✎ A=0/B random trains (numpy: 0.3027→0.0034); ✎ A init scale; ✎ "Adam adapts to α"; ⚖ fixed α vs fixed α/r → rsLoRA α/√r; ✎ GQA: 70B r16 qkvo = 65.5M not 83.9M; ✎ print_trainable_parameters total 6,755,192,832 |
| fine-tuning/peft/qlora | FT 3.5; LT Ch7 L5; RE Quantization L7 (QLoRA sections) | ✎ NF4 level values; ✎ 70B trainable 83.9M → 65.5M; ✎ r64 all-linear 7B 167.8M → 159.9M; ⚖ 7B budgets (60/112/126 GB; 6–10 GB); ⚖ "~1% gap" vs paper's parity; ❓ 20–30% slowdown; NF4 error 0.85× INT4 measured |
| fine-tuning/peft/dora | FT 3.6 (DoRA) | ✎ LoRA changes magnitude too (coupled, per paper); ❓ size of gain; rank demo: rank-16 LoRA misses 83% of per-row rescaling |
| fine-tuning/peft/ia3 | FT 3.6 (IA³); LT Ch7 L6 §4 | 614,400 verified; merge identity verified; ✦ T-Few, LR note |
| fine-tuning/peft/loftq | FT 3.6 (LoftQ) | ✎ gains concentrate at 2–3 bits / low rank; numpy LoftQ: error 0.092 → 0.072 |

Archived: FT 3_PEFT_Methods (all 7 lessons); LT Chapter_07 lessons 04–06; LT Chapter_08 lesson 01.
Still in inbox: RE Quantization Lesson_7 (NF4 construction → inference quantization page).

## Fine-tuning — objectives I (2026-12-02)

| Page | Sources merged | Marks |
|---|---|---|
| fine-tuning/objectives/domain-adaptation | FT 5.1; LT Ch7 L1 | ✎ CPT throughput (5B tok/h → ~75M tok/h; 50B tokens ≈ 28 days on 8×A100); ⚖ CPT LR (1e-4–5e-5 vs 1e-5–5e-5 vs 2e-5 → re-warm/re-decay, Ibrahim 2024); ✎ lm_head rows of new tokens; ❓ MedQA 58/62/71 case numbers; ❓ "<1B tokens" threshold |
| fine-tuning/objectives/instruction-tuning | FT 5.2; LT Ch7 L3; I&D 05 §E6 | ✎ Alpaca ≈ text-davinci-003 (90 vs 89), not "often preferred"; ✎ LLaMA-3 template `\n\n`; ✎ multi-turn code trains role headers; ⚖ always mask vs instruction modelling (Shi 2024); ✦ Gekhman 2024 hallucination |
| fine-tuning/objectives/sft-data-preparation | LT Ch7 L7 | ✦ near-dup (measured 7 → 4), pad=EOS bug, packing cross-contamination, decontamination, padding side |
| fine-tuning/objectives/chat-templates ★ | FT 5.2 §Templates; LT Ch7 L3 §2 (missing core concept) | ✦ generation prompt, Jinja templates, double BOS (demo), untrained special tokens, stop tokens |

Archived: FT 5_Training_Objectives Lesson_5_1, 5_2; LT Chapter_07 lessons 01, 03, 07.
Still in inbox: I&D 05 (other sections).
| fine-tuning/objectives/tool-calling | FT 5.4; LT Ch5 L4 | ✎ Tokyo/London is parallel, not sequential; ↻ leaderboard list dated; schema-validation Run-it (2/6 valid) |
| fine-tuning/objectives/structured-output | LT Ch5 L6 | ✦ renormalisation distortion (12% valid mass demo), Tam et al. 2024 format-restriction effect, field order, engines |

Archived additionally: FT Lesson_5_4; LT Chapter_05 lessons 04, 06.
| fine-tuning/objectives/code-models | FT 5.5 (non-FIM, non-pass@k); LT Ch5 L7 | ✎ StarCoderData 783 GB (~250B tokens) not 783B tokens; ✎ MBPP 974 problems; ✦ weak-test false positive (mean passes as median), sandboxing |
| fine-tuning/objectives/fill-in-the-middle | Supp FIM; FT 5.5 §FIM | ✎ loss on whole sequence (not middle-only); ✎ FIM rate 0.5–0.9 ("FIM for free"); ✎ fine-tuning FIM possible but inefficient; ✎ model-specific sentinels/end token |

Archived additionally: Supplemental/Supp_Fill_In_The_Middle; LT Chapter_05 lesson 07. FT Lesson_5_5 kept (pass@k → evaluation).
| fine-tuning/objectives/reasoning-training | FT 5.3 (CoT, R1, thinking, practical); LT Ch5 L5 | ✎ R1 pipeline: emergence in R1-Zero, stage 3 SFT from base (~800K), stage 4 is RL not DPO; ✎ zero-shot "step by step" is Kojima 2022; ✦ distillation > small-model RL, GSM-Symbolic, unfaithful CoT; perturbation Run-it |
| fine-tuning/objectives/multilingual | LT Ch5 L8 | ⚖ "2–4×" token tax → measured 6.2× / 4.3× / 1.1×; ✎ Swahili Arabic loanwords via trade (pre-colonial); ✦ curse of multilinguality, language confusion |
| fine-tuning/objectives/refusal-calibration | LT Ch5 L10 | ⚖ "fix lives in alignment only" vs Bianchi 2023 balanced safety SFT; ✦ XSTest/OR-Bench/HarmBench; threshold-vs-separation demo (2% under → 49% over) |

Archived additionally: LT Chapter_05 lessons 05, 08, 10. FT Lesson_5_3 kept (ORM/PRM, GRPO → alignment).
| fine-tuning/objectives/slm-training | FT 5.6 | ✎ Phi-1 data (6B filtered web + 1B GPT-3.5 synthetic) and comparison (GPT-3.5, not GPT-3); ✎ Phi-3-mini is MHA (GQA is Phi-3-small); ✎ SwiGLU 8/3 ratio keeps params; ❓ LLaMA-3 comparison numbers; embedding-share Run-it (21.3%) |
| fine-tuning/objectives/knowledge-distillation | Supp KD; FT 5.6 Pillar 3; Case Study 4 Step 7 | ⚖ opposite α conventions; ✎ T = 4–10 is classic KD, LLM KD T ≈ 1–2; ❓ case-study results table; ✦ forward vs reverse KL (demo), GKD, Gemma 2 / Llama 3.2 logit distillation |
| fine-tuning/objectives/llm-vs-slm | FT 5.7 (excluding scaling, MoE) | ✎ GQA not universal; ✎ Phi-3-mini 3.3T tokens; ✎ GPT-3.5 size unpublished; ✎ "most Phi data GPT-4 generated"; ❓ 4-bit quality %; bandwidth-bound speed Run-it (18.4×) |

Archived additionally: FT Lesson_5_6, Lesson_5_7; Supplemental/Supp_Knowledge_Distillation. Case_Study_4 kept (other steps).

## Fine-tuning — hyperparameters and diagnostics (2026-12-02)

| Page | Sources merged | Marks |
|---|---|---|
| fine-tuning/hyperparameters/fine-tuning-hyperparameters | LT Ch8 L2, L3, L4, L7 (lab) | ✎ LoRA LR 1e-4–3e-4, not the full-FT 10–100× rule (lesson and lab said 1e-5–3e-5); ✦ LIMA loss-vs-quality, step-count calculator; numpy LR Run-it (LoRA needs 3× LR in toy) |
| fine-tuning/diagnostics/fine-tuning-triage | LT Ch7 L8; FT 8.5 FM1, FM5, flowchart | merged two flowcharts; ❓ 1:1–1:2 general-data ratio; ✦ LoRA-LR underfitting cause; overfitting Run-it (best epoch 35) |

Archived: LT Chapter_08 lessons 02, 03, 04, 07; LT Chapter_07 lesson 08 (Chapter_07 inbox folder now empty).
Still in inbox: LT Ch8 L5 (§2–4 → eval design); FT 8.5 (FM3 reward hacking, FM4 mode collapse → alignment).

**Fine-tuning area complete: 29 pages** (4 foundations, 9 PEFT, 14 objectives, 1 hyperparameters, 1 diagnostics). Multi-LoRA serving is scheduled in the inference area.
| fine-tuning/foundations/rag-vs-fine-tuning ★ | LT Ch5 L11 (menu row); llm_and_gen_ai.md §8 (roadmap) | ✦ new comparison page (missing concept): Ovadia 2024, Gekhman 2024, RAFT |
