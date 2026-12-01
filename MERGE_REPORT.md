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
