# Coverage list: LoRA family

Every claim, number, formula and question in the inbox notes, and where it lives now.
Status: **kept** (same content, rewritten for clarity) · **improved** (deeper or more precise) · **fixed** (the note was wrong or incomplete; reason given) · **gap** (not in the notes; added).

Page abbreviations: **LoRA**, **rsLoRA**, **DoRA**, **AdaLoRA**, **NF4**, **QLoRA**, **Choose** (`choosing-lora-variant`), **Q&A** (`lora-family-qna`), all under `fine-tuning/peft/`. "§" = section heading on the page. "P" = Practice card, "C" = Checkpoint, "T" = Test yourself.

---

## `inbox/lora.md` → LoRA

| # | Note content | Where now | Status |
|---|---|---|---|
| 1 | Abstract: freeze weights, inject trainable rank-decomposition matrices into each layer | § The core idea | kept |
| 2 | GPT-3 175B: 10,000× fewer trainable params, 3× less GPU memory | § What it costs; T numbers | kept (checked against paper) |
| 3 | Hypothesis: the weight change has low "intrinsic rank" | § The core idea; § Why a small change…; Insight callout | kept |
| 4 | Train dense layers indirectly through a rank decomposition of the change | § The core idea | kept |
| 5 | Advantage 1: share one frozen model, swap A,B per task, less storage and switching overhead | § Deploying | kept |
| 6 | Advantage 2: up to 3× lower hardware barrier; no gradients/optimizer state for most params | § Training: what gets gradients; § What it costs | kept |
| 7 | Advantage 3: linear design, merge, no inference latency by construction | § The core idea (why mergeable); § Deploying | kept |
| 8 | Weight matrices are full-rank; Aghajanyan: low intrinsic dimension, learns despite a random projection | § Why a small change can be enough | improved (full section) |
| 9 | $W_0+\Delta W = W_0+BA$, shapes, $r\ll\min(d,k)$; $W_0$ frozen; same input, outputs summed | § The core idea | kept |
| 10 | $h=W_0x+BAx$ | § The core idea; T formulas | kept |
| 11 | A random Gaussian, B zero, so ΔW = 0 at start | § Initialisation | improved (gradient argument, table, first step) |
| 12 | Scale by α/r; with Adam tuning α ≈ tuning the LR; set α to first r and don't tune | § The scale α / r | improved (why, consequences, rsLoRA) |
| 13 | As params grow, LoRA → full fine-tuning; adapters → an MLP; prefix → can't take long input | § The core idea ("Where it ends up…") | kept |
| 14 | Deploy: compute $W=W_0+BA$; switch task by subtracting BA and adding B'A' | § Deploying | kept |
| 15 | Three research questions (which matrices; is ΔW rank-deficient; ΔW vs W) | answered in § Where to put LoRA, § Choosing the rank, § What the update actually learns | kept |
| 16 | All budget in Wq or Wk is worse; Wq+Wv best; rank 4 enough, so prefer more matrices | § What the paper found (full table) | improved (paper's numbers added, verified) |
| 17 | Very small r already competitive (more so for Wq,Wv) | § Choosing the rank | kept |
| 18 | Subspace similarity of r=8 vs r=64 and across seeds; top directions useful, rest noise | § Choosing the rank | kept |
| 19 | ΔW vs W: project W onto ΔW's subspace $U^\top W V^\top$ | § What the update actually learns | kept |
| 20 | ΔW correlates with W more than random | same | kept |
| 21 | ΔW amplifies directions not emphasised in W | same; Insight callout | kept |
| 22 | Amplification 21.5 ≈ 6.91/0.32 at r=4; smaller at r=64 | same | improved (r=64 ≈ 2×, from the paper) |
| 23 | Conclusion: amplifies task features learned but not emphasised in pretraining | same; P "What does ΔW learn" | kept |

## `inbox/intrinsic_dimensionality.md` → LoRA § Why a small change can be enough

| # | Note content | Where now | Status |
|---|---|---|---|
| 1 | Definition: minimum free parameters to reach satisfactory performance | § The idea | kept |
| 2 | Full space vs effective subspace, $d\ll D$ | § The idea | kept |
| 3 | $d_{90}$ upper bound (90% of full FT) | § The idea; C; P | kept |
| 4 | Connection to LoRA: both rest on "adaptation updates are low-dimensional" | Insight callout; P "How does LoRA relate…" | kept |
| 5 | $\theta^D=\theta_0^D+P(\theta^d)$; why freeze $\theta_0$ (priors; search for an offset) | § The idea | kept |
| 6 | Projection P; dense D×d too big; Fastfood/Hadamard structured projection | § The idea | kept |
| 7 | Larger models → lower intrinsic dimension: richer basis; over-parameterisation smooths optimisation | § What they found; P | kept (+ "after the same pretraining", from paper) |
| 8 | Generalisation on small data: effective vs raw complexity; compression bounds independent of D | § What they found; P | kept |
| 9 | Limitations: upper bound; task-dependent | § What they found (last paragraph) | kept |
| 10 | Bridge: LoRA is structured, per-layer, hardware-friendly vs global random projection | Insight callout; P | kept |
| — | RoBERTa MRPC ≈ 200 params; pretraining lowers intrinsic dimension | § What they found; T numbers | gap (from the paper's abstract) |
| — | "Intrinsic dimension ≠ rank of ΔW" | Misconception callout | gap |

## `inbox/lora_qna.md` → LoRA Practice

| # | Question in the note | Card | Status |
|---|---|---|---|
| 1 | Why can the update be two smaller matrices? | P recall "Why can a weight update…" | improved (5-part) |
| 2 | Why are the original weights frozen? | P recall | improved (memory numbers; backprop still flows) |
| 3 | What does r represent? | P recall | kept |
| 4 | Why scale with α? | P recall "Why is the update scaled by α/r?" | fixed (note said "alpha is not the learning rate" only; with Adam it acts as an LR multiplier) |
| 5 | Why can LoRA be merged? | P recall | improved (task switching, when not to merge) |
| 6 | What does rank deficiency tell us? | P recall | improved (evidence) |
| 7 | Mental model (6 steps) | § The whole idea in six steps | kept |
| 8 | Why A random, B zero (+ follow-up: why A gets no gradient at step 1) | P recall; § Initialisation | kept |
| 9 | Why LoRA saves optimizer but not activation memory | P recall; § Training; C | improved (LoRA-FA, checkpointing) |
| 10 | Why apply LoRA to Q and V | P recall; § Where to put LoRA | improved (paper numbers; modern "all linear") |
| 11 | Rank 8 → 64 | P recall | improved (three causes) |
| 12 | Why higher rank can fail | P recall; § Choosing the rank | kept |
| 13 | LoRA vs full fine-tuning | P recall; § What it costs | improved (learns less / forgets less) |
| 14 | Selection vs aggregation framing | § What each attention projection changes | kept |
| 15 | Modify Q, keep K: $\Delta S=\Delta QK^\top/\sqrt{d_k}$ | § same; P | kept |
| 16 | Modify V only: $\Delta O = A\Delta V$ | § same; P; C | kept |
| 17 | Modify both Q and V: where to look + what to extract; no guarantee | § same; P | kept |
| 18 | Why train both A and B? | P recall; § Training | improved (LoRA-FA trade-off) |
| 19 | Backprop through frozen layers: $\partial L/\partial x=W_0^\top\partial L/\partial y$ | § Training; Trap callout; P | kept |
| 20 | Freeze A, train only B: limitation | merged into #18 (same question) | kept |
| 21 | First optimizer step: only B moves | P recall; § Initialisation; C | kept |
| 22 | LR vs α: why not interchangeable | P recall | improved |
| 23 | Changing r with α fixed: three consequences; fixes (scale α, rsLoRA) | § The scale α / r | kept |
| 24 | r16 α32 → r64: scale 2 → 0.5 | P grill; C | kept |
| 25 | rsLoRA r16 → r64: 8 → 4 | P grill; C | kept |

## Previous LoRA page (verified content carried over)

| Content | Where now | Status |
|---|---|---|
| Gradient formulas and "each gradient is multiplied by the other matrix" | § Training; Insight callout | kept (+ step-by-step derivation) |
| Initialisation table incl. A=0/B random trains, A=B=0 dead (Hayou et al.) | § Initialisation | kept (correction notes removed, content fixed silently) |
| Kaiming init of A in PEFT | § Initialisation; Code | kept |
| α/r vs α/√r vs fixed ratio plot | § The scale α / r | kept |
| GQA-aware parameter counts and calculator | § Counting parameters correctly | kept |
| Rank/targets table; breadth beats depth; QLoRA all-linear | § Where to put LoRA | kept |
| Merging; multi-adapter serving; merging into 4-bit base | § Deploying; Trap callout | kept |
| Code (LoRALinear, PEFT, print_trainable_parameters total 6,755,192,832) | § Code | kept |
| Defaults (r=16, α=32, dropout 0.05, LR 1e-4–2e-4, 1–3 epochs) | § Code | kept |
| Gotchas (rank-LR confound, wrong target modules, quantized merge) | § When it goes wrong | kept |
| Biderman et al. learns less / forgets less | § What it costs; P | kept |
| Practice: init, GQA count, "raise rank?", "can't forget" critique, dead-adapter incident, two Run-it snippets, explain script | Practice | kept |
| Gaps added | rank-sweep incident; energy Run-it snippet; LoRA-FA; "when it goes wrong" table | gap |

---

## `inbox/rsLora.md` → rsLoRA

| # | Note content | Where now | Status |
|---|---|---|---|
| 1 | Motivation: higher rank = more capacity, but α/r shrinks; bad interaction of capacity and learning dynamics | § The problem; C | improved (effective-LR explanation, "curves overlap" evidence) |
| 2 | Solution: s = α/√r; $W'=W_0+\frac{\alpha}{\sqrt r}BA$ | § The idea; T formulas | kept |
| 3 | Why √r: variance ∝ r, std ∝ √r; theoretical, not guaranteed per adapter | § Where the square root comes from; Trap callout; Refresher (√n sums) | improved (derivation via sum of rank-1 terms; gradients carry same factor; "gradient collapse") |
| 4 | Benefits (5 bullets) | § What it costs, and what you get | kept |
| 5 | Training vs inference implications (merged/unmerged) | § What it costs; P "implications" | kept |
| 6 | Limitations (5 bullets) | § Limits; P "limitations" | kept |
| 7 | Comparison table | § What it costs (table) | kept |
| 8 | Main takeaway | § The whole idea in four lines | kept |
| — | Three scaling rules side by side (α/r, constant ratio, α/√r) with plot | § The three scaling rules; Redraw | gap |
| — | Worked numbers α=32, r 16→64; r 4→256 falls to ≈1/8 (Run-it) | § same; P grill; Run-it | gap (verified numerically) |
| — | Enabling rsLoRA at fixed α raises the scale √r× (4× at r=16) | Trap callout; P grill | gap |
| — | rsLoRA without the flag: α_std = α√r; PEFT `use_rslora` | § Using it; P | gap |
| — | `lora_qna` #23–25 (α/rank questions) | linked to LoRA § The scale α / r (not repeated) + P grill | kept |

## `inbox/dora.md` → DoRA

| # | Note content | Where now | Status |
|---|---|---|---|
| 1.1 | Revisiting LoRA $W'=W_0+BA$ | Refresher (links LoRA) | kept (overlap → link) |
| 1.2 | Magnitude and direction; w1, w2, w3 examples | § The question | kept |
| 1.3 | Additive update changes both ([3,4]+[1,0]); parallel/perpendicular updates; the subtle limitation | § What an additive update does; Misconception callout; C | kept |
| 1.4 | ΔM, ΔD definitions; correlations −0.62 / +0.83 / −0.31; interpretation; qualification | § The evidence; table; Trap callout; C | kept (values verified against paper) |
| 2 | $W=m\odot V/\lVert V\rVert_c$; shapes; column-wise | § The core idea | kept (+ PEFT per-output-feature note) |
| 2.1 | Two explicit controls; normalisation essential | § What this gives you; VectorPlay | kept (+ lamp image from old page) |
| 2.2 | Not completely independent | Misconception callout; P | kept |
| 3 | Init m=‖W0‖c, V=W0 → W=W0 | § Initialisation | kept |
| 3.1 | Trainable vs frozen (m, A, B; W0, V) | § Initialisation (table) | kept |
| 4 | DoRA formula with ΔV=BA, α/r scaling | § The DoRA formula | kept |
| 4.1 | LoRA vs DoRA formulas and parameterisation | § The DoRA formula (table) | kept |
| 4.2 | A Kaiming, B zero → W'=W0 | § Initialisation (links LoRA init) | kept |
| 5.1–5.3 | Direction gradient (scale + projection), geometric view, magnitude gradient | § How the gradients split | kept (+ worked numbers [3,4], g=[1,0]; finite-difference Run-it) |
| 5.4 | P=I−uuᵀ properties | § Why the projection is clean | kept |
| 5.5 | Gradient reaches A, B | § How it reaches A and B | kept |
| 5.6 | Gradient covariance claim, with qualification | § What the paper claims; Trap callout | kept |
| 6 | DoRA vs weight normalisation | § DoRA vs weight normalisation; P | kept |
| 7 | Merging, no latency, dynamic adapters | § What it costs (Inference) | kept |
| 8.1–8.5 | Limitations incl. "magnitude ≠ importance" | § Limits; Misconception callout | kept |
| 9 | LoRA vs DoRA table | § LoRA vs DoRA | kept |
| 10 | Q1–Q8 | P recall (all eight, five-part) | improved |
| 11 | Final mental model (10 steps) + central idea | § The whole idea in ten steps | kept |
| — | Per-row rescale is full-rank; rank-16 misses 83% (old page Run-it) | § One change LoRA struggles with; Run-it | kept (from previous page, re-verified) |
| — | Parameter overhead: +1,359,872 on 39,976,960 (≈3.4%) for LLaMA-2-7B r=16 | § What it costs; P grill | gap (computed) |
| — | Norm detached in backward: −24% memory LLaMA, −12% VL-BART | § What it costs | gap (paper §4.3, verified) |
| — | Results 74.7→78.4 etc., +1.0 to +4.4; half-rank DoRA beats LoRA | § What it costs; T numbers | gap (paper Table 1, verified) |
| — | PEFT `use_dora`, combinations (rsLoRA, 4-bit base) | § Using it | kept (old page) / gap |
| — | When it goes wrong table | § When it goes wrong | gap |

## `inbox/adaLora.md` → AdaLoRA

| # | Note content | Where now | Status |
|---|---|---|---|
| 1 | Problem: even budget, identical rank, importance varies | § The problem; C | kept |
| 2 | Goal: allocate budget by importance; high rank for critical, prune less important | § The problem | kept |
| 3 | SVD truncation and its cost O(min(d1,d2)d1d2) | § Controlling rank; P | kept |
| 4 | Δ=PΛQ mimics SVD; Λ zero-init, P,Q Gaussian | § Controlling rank | kept |
| 5 | Orthogonality regulariser R(P,Q) | § Keeping it SVD-like; T formulas | kept (+ full objective with γ, from paper) |
| 6 | Triplets G_i | § Controlling rank; C | kept |
| 7 | Only drop singular values, keep vectors (future recovery, stability) | § Why not just prune LoRA's pairs? | kept |
| 8 | Structured pruning of BA doublets: two disadvantages; ablation | § same; Insight callout; Run-it (1.37×) | improved (numerical demo) |
| 9 | Triplet importance S_k,i formula; averaging | § Scoring importance, Step 3 | kept |
| 10 | Sensitivity I = |w∇w| | § Step 1 | kept |
| 11 | Budget starts slightly higher, gradually reduced | § The budget schedule | kept |
| 12 | Q1 (why singular values, not elements of A, B) | P recall | kept |
| 13 | Q2 (zero singular value: gradients) | § What happens to a masked triplet's gradients; Trap callout; P; Run-it | improved (forward/backward split, numerical check) |
| 14 | Q3 (why explicit allocation if λ has gradient) | § Then why not let gradient descent decide?; P | kept |
| 15 | Q4 (how the budget changes) — **unanswered in note** | § The budget schedule (three phases, cubic formula, plot, worked number); P; P grill | gap (answered from the paper) |
| — | Smoothed sensitivity Ī, uncertainty Ū, score Ī·Ū; β1=β2=0.85 | § Step 2 | gap (paper Eq. 10–12, verified) |
| — | Λ gradient step then top-b(t) masking; global budget across matrices | § Allocating the budget | gap |
| — | Allocation every step / every ΔT | § The budget schedule | gap |
| — | Findings: more rank to FFN and top layers; best at small budgets; +1.2 F1 SQuAD 2.0 | § What it found | gap (paper, verified) |
| — | Cost: +11% MNLI, +16% SQuAD v2; memory at initial budget | § What it found; P | gap |
| — | PEFT AdaLoraConfig and `update_and_allocate` loop | § Using it; Trap callout | gap (PEFT docs, verified) |
| — | Limits, when to use, serving with uneven ranks | § Limits; § When to use it; P grill | gap |

## `inbox/nf4.md` → NF4

| # | Note content | Where now | Status |
|---|---|---|---|
| 1 | Why NF4: 16 codes; uniform vs FP4 vs NF4 | § The question NF4 answers; C | kept |
| 2 | Quantile; CDF; quantile function | § Quantiles; C | kept |
| 2 | Empirical CDF cost; approximate algorithms err at outliers | § Quantiles | kept |
| 2 | Theoretical quantiles: W~N(0,σ²), Z=W/σ; "only approximately normal" | § Why NF4 can skip the estimation; Misconception callout | kept |
| 3 | Codebook definition; boundaries vs values | § Building the codebook | kept |
| 4 | Equation 4; why 2^k+1; midpoint ≠ mean | § Step 1; P | kept |
| 5 | Symmetric zero problem (padding, masking, pruning) | § Step 2 | kept |
| 6 | 7 + 1 + 8 (8 + 9 − 1) | § Step 3; C; P | kept |
| 7 | Normalise by max | § Step 4 | kept |
| 8 | 16-value table with codes; 5 observations | § The 16 values | kept |
| 9 | Quantize steps 1–5 (block 64, absmax, normalise, argmin, store, dequant) | § Five steps for one block; Redraw diagram | kept |
| 10 | Full example W=[−1.2…1.1]: indices, codes, reconstruction, errors; 1.1→1.2; exact zero | § A full worked example; C; P grill | kept (re-verified) |
| 11 | Uniform vs NF4; codebook fixed, not learned | § How much better is it?; Insight callout | kept |
| 12 | Misconceptions 7.1–7.7 | § What NF4 is not (table); Misconception callouts; T traps | kept |
| 13 | Interview explanation | Practice explain script | kept |
| 14 | Quick revision table (14 rows) | Test yourself card + § The whole idea in three lines | kept |
| 15 | Source (NeurIPS PDF, Appendix H) | Resources (arXiv) | kept |
| 16 | Final mental-model chains | T chains; § The whole idea in three lines | kept |
| — | How the real table is built (δ ≈ 0.9677, 9/8 points, Q(1)=∞) | § How the real table is computed; P grill; Run-it | gap (verified to 6 decimals) |
| — | NF4 vs 16 even levels MSE ≈ 0.83× on Gaussian blocks | § How much better; Run-it | gap (computed) |
| — | "Information-theoretically optimal" means equal code usage, not minimum error | Trap callout | gap |
| — | Absmax and block-wise motivation; 0.5 bits/param scale cost | Refresher; § Why blocks | kept (from qlora.md) |
| — | QuantViz INT4 vs NF4 | § How much better | gap (reused component) |

## `inbox/qlora.md` → QLoRA

| # | Note content | Where now | Status |
|---|---|---|---|
| 1 | Headline: 65B >780 GB → <48 GB | § The core idea; T numbers | kept (+ where 780 comes from: ≈12 B/param) |
| 2 | 16 bytes/param table | § The problem | kept |
| 3 | LoRA alone 130 GB; quantization alone can't train | § The problem; C | kept |
| 4 | Absmax Int8, outliers, block 64 | NF4 Refresher; § Block-wise quantization (links NF4) | kept (detail on NF4 page) |
| 5 | NF4 brief | Refresher + link to NF4 page | kept (overlap → NF4 page) |
| 6 | What's stored; error fixed for the run | § Block-wise quantization | kept |
| 7 | NF4 > FP4 > Int4; FP4 ~1 point behind | § Block-wise quantization | kept |
| 8 | Double quantization: 0.5 → 0.127 bits; FP8, block 256; mean subtraction; ~3 GB; doubleDequant | § Double quantization (all subsections); C; Run-it | kept (Run-it verified 3.03 GB) |
| 9 | Paged optimizers: unified memory, spikes, why optimizer state, cost, HF names | § Paged optimizers; C | kept |
| 10 | Storage vs compute; forward formula; diagram | § Store in 4 bits, compute in 16; § Forward; Redraw | kept |
| 11 | Backward: ∂E/∂L yes, ∂E/∂X yes, ∂E/∂W no; dequantize again | § Backward (table); Trap callout; C | kept |
| 12 | Training flow (6 steps) | § The training loop | kept |
| 13 | LLaMA-7B memory 5,048 / 567 / 26 MB | § What the paper measured; Insight callout | kept |
| 14 | 65B budget | § A 65B budget | kept |
| 15 | 5 reasons not to train 4-bit directly; LoRA compensates | § Why not train the 4-bit weights directly?; C | kept |
| 16 | Findings: all-linear, rank 8–256, matches 16-bit, bigger 4-bit beats smaller 16-bit | § What the paper found | kept |
| 17 | Data: OASST1 9k vs FLAN 450k; MMLU ≠ chat; response-only loss | § Data and evaluation | kept |
| 18 | Hyperparameters | § The paper's hyperparameters (table) | kept |
| 19 | HF code; non-quantized layers | § Code | kept |
| 20 | Merging options; QA-LoRA | § After training; Trap callout | kept |
| 21 | Limitations | § Limitations | kept |
| 22 | Cheat sheet (Guanaco 99.3%, 24 h) | § Data and evaluation; T numbers | kept |
| — | Old page: by-hand Stepper (2×3 block), memory Calculator, budget-accounting note, GQA count, numel undercount, compute-dtype and merge incidents | § By hand; § Memory; § Setting it up; Break-it | kept (verified content carried over) |

## `inbox/qlora_qna.md` → QLoRA Practice (+ NF4 Practice for Q7–Q11)

| Questions | Where now | Status |
|---|---|---|
| Q1–Q6 | QLoRA P recall | improved (five-part, type + level from 🟢🟡🔴) |
| Q7–Q11 (NF4) | NF4 P recall | improved (NF4 has its own page) |
| Q12–Q36 | QLoRA P recall (one card each) | improved |
| Q37–Q40 | QLoRA P grill | improved (memory estimate, config, OOM/NaN, 24 GB 33B) |
| All 40 | Also in Q&A hub, filterable | gap (hub) |

## `inbox/variant_qna.md` → Choose + Q&A

| # | Note content | Where now | Status |
|---|---|---|---|
| 1 | Five questions per variant (limitation, change, mechanism, pros/cons, when) | Choose § One picture, § Side by side; Choose P recall; each page's sections | kept |
| 2 | Priority table: LoRA, QLoRA, rsLoRA, DoRA, AdaLoRA | One page each + Choose | kept |
| 3 | LoRA+, VeRA, OFT/BOFT (low priority) | not covered | excluded by agreement ("only the six") |
| — | Decision path by binding constraint; DecisionTree | Choose § Choosing | gap |
| — | Combinations table | Choose § Combining variants | gap |
| — | Scenario drills with twists (6 drills, 13 stages) | Choose § Scenario drills | gap |
| — | Interview answer frame | Choose § Answering…; Q&A Insight callout | gap |
| — | Cross-variant questions | Q&A page practice | gap |

## PEFT overview, early methods, LoftQ (sources in `archive/`; no `inbox/` notes exist for these)

Pages: **Overview** = `peft-overview` · **Early** = `adapters-prompt-prefix-tuning` · **LoftQ** = `loftq`.

### `archive/Fine_Tuning/3_PEFT_Methods/Lesson_3_1.md`

| Note content | Where now | Status |
|---|---|---|
| Day-one OOM: 112 GB to train vs 14 GB to run, 8× | Overview § The problem | kept |
| Memory table (FP32 gradients, 18 bytes, "~112 GB") | Overview § The problem table (16 bytes) + trap "16 or 18 bytes" | fixed: 18 × 7B = 126 GB; standard count is 16 bytes → 112 GB |
| Why Adam needs m and v; SGD saves memory but converges worse | Overview § Before you start (Adam refresher) | kept |
| Four-step mixed-precision loop (forward BF16, gradients, FP32 update, sync) | Overview § The problem, numbered list | kept |
| Activations come on top | Overview § The problem; trap "PEFT doesn't shrink activations"; grill (8k tokens) | improved |
| Interview note "why is fine-tuning expensive" (2 A100s) | Overview Practice recall #1 | kept |
| Catastrophic forgetting: cause, detection, interview note | Overview § Before you start, § The problem; Practice recall #2 | kept |
| Ideal solution: 3 properties | Overview § The idea | kept |
| Full FT vs PEFT diagram | Overview § The idea (formula $M_{full}$ vs $M_{PEFT}$) | improved |
| Savings table (~20M params, 0.3%, ~18 GB, 1× 3090) | Overview § What each costs (8.4M, 134 MB, fits one 24 GB GPU) | fixed: r=16 on q,v is 8.4M |
| "90–98% / within 1–3%" quality; LoRA can beat full FT on narrow tasks | Overview § What each costs, trap "Quality percentages are not facts" | fixed: flagged unsourced; supported claims stated |
| PEFT landscape diagram | Overview § Where the new parameters can go (diagram) | improved (by injection point) |

### `archive/Fine_Tuning/3_PEFT_Methods/Lesson_3_2.md` (adapters)

| Note content | Where now | Status |
|---|---|---|
| Idea, residual, near-zero init = no-op | Early § Adapters; recall #2 | kept |
| Placement: Houlsby (2) vs Pfeiffer (1); diagram after Add & LayerNorm | Early § Adapters diagram + bullets | fixed: adapter sits inside the residual branch |
| Module formula, bottleneck r | Early § Adapters; key formula | kept |
| Params 33.5M / 16.8M | Early § Adapters (33.8M / 16.9M) | fixed: biases included |
| Why no merge (GELU); interview note | Early § Adapters "Why it can't be merged"; recall #3; Run-it 68% | kept |
| "5–10% slower inference" | Early § Adapters "What that costs" | fixed: +20–30% at batch 1, +2–3% at batch 32 (Hu et al.) |
| When to use / not use (multi-task, full depth, continual learning, <1B) | Early § Adapters "Where adapters still fit"; grill #5 | kept |
| Legal + medical two-tenant example; "impossible with LoRA" | Early trap "Adapters are best for serving many tasks"; grill #1 | fixed: multi-LoRA serving |

### `archive/Fine_Tuning/3_PEFT_Methods/Lesson_3_3.md` (prompt and prefix)

| Note content | Where now | Status |
|---|---|---|
| Change what the model sees vs is; hard vs soft prompts | Early § The common thread; § Prompt tuning diagram | kept |
| Prompt tuning mechanism, $n\times d$ = 81,920 (0.0012%) | Early § Prompt tuning | kept |
| Large-model dependency (~10B), interview note | Early § Prompt tuning; recall #5; Checkpoint | kept |
| Prefix: why depth, $K'=[P_k;K]$, diagram, $2ndL$ = 2.6M | Early § Prefix tuning | kept |
| Comparison table; "prefix still needs 1B+" | Early § Side by side; grill #3 | fixed: works at 345M |
| Why both rarely used; where still used | Early § Why LoRA replaced them; grill #5 | kept |
| "Prompt tuning for API-only models" | Early trap "Not for API-only models"; grill #2 | fixed: needs weight access |
| GPT-3 sentiment example (245,760) | Early § Prompt tuning "Example"; Run-it prints it | kept |
| — | Vocabulary init, non-portability, MLP reparameterisation, interpolation view, P-tuning v2 | added (from previous pages) |

### `archive/Fine_Tuning/3_PEFT_Methods/Lesson_3_6.md`

| Note content | Where now | Status |
|---|---|---|
| Limitation 1 (magnitude) + DoRA section | DoRA page (already covered) | kept |
| Limitation 2 + IA³ section (614K, few-shot) | Overview § Where the new parameters can go (one line), table, 200-example grill | kept at one line (IA³ page removed by request) |
| Limitation 3: QLoRA init leaves error uncompensated; "first several hundred steps wasted" | LoftQ § The problem; trap; grill #1 | fixed: modest at 4-bit, large at 2–3 bits |
| LoftQ objective, alternating algorithm, one-off | LoftQ § The idea, § How it works | kept |
| Result: faster convergence, better at r=4/8; "gain is consistent" | LoftQ § When it helps table | fixed: concentrated at low bits / low rank |

### `archive/Fine_Tuning/3_PEFT_Methods/Lesson_3_7.md`

| Note content | Where now | Status |
|---|---|---|
| Full comparison table (8 methods) | Overview § What each costs | improved: verified counts; unsourced quality % and memory guesses dropped |
| Decision framework tree | Overview § Choosing (6-step list) | fixed: multi-task → multi-LoRA; IA³ as option, not default |
| Scenarios 1–6 | Overview § Choosing table | kept (scenario 3 fixed) |
| 70B: "~130 GB" | Overview table + Checkpoint + grill #1 | fixed: ≈138 GB |
| What interviewers test; never just a name; know 3 mechanisms | Overview § Choosing last paragraph; grill #5 | kept |
| Interview note: 70B support bot, 500 req/min | Overview grill #1 | kept |
| Methods to rule out (prompt, prefix, IA³ at scale) | Early § Why LoRA replaced them; Overview § Choosing steps 2–4 | kept |
| Quick reference card | Overview § Choosing table | merged |

### `archive/LLM_Training/Chapter_07/lesson_06.md`

| Note content | Where now | Status |
|---|---|---|
| §1 Shared goal, different mechanisms | Overview § Where the new parameters can go; Early § The common thread | kept |
| §2 Prefix tuning; "inputs vs computation" | Early § Prefix tuning; insight "Prefix attention is a blend"; grill #4 | kept |
| §3 Adapters; sequential vs parallel | Early § Adapters | kept |
| §4 IA³ (init to 1) | Overview one-line mention | kept at one line |
| §5 Comparison; why LoRA remains default | Overview table; Early § Side by side, § Why LoRA replaced them | kept |
| Self-check 1–3 | Early recall #3, grill #4; Overview 200-example grill | kept |

## Removed

| Item | Action |
|---|---|
| IA³ page (`fine-tuning/peft/ia3`) | deleted; registry entry removed; `related` links removed from peft-overview and adapter-tuning; table link made plain text |
| `adapter-tuning`, `prompt-tuning`, `prefix-tuning` pages | merged into `adapters-prompt-prefix-tuning`; old URLs redirect; registry entries merged |
