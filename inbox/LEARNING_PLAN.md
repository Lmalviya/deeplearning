# Learning plan: fine-tuning → post-training → RLHF

Reset start date: 2026-12-06. Audience: me, relearning ML for interviews, with basic ML knowledge.

## How each page is made (the loop)

1. **Brief (in chat):** sections, 5–10 key claims and numbers, source papers, standard vs current methods. I say go or change the scope.
2. **Build:** the page in `format: learn` (see `inbox/web_prompt.md` for the format). Numbers fact-checked, run-it snippets run locally, site checks pass.
3. **Verify list:** the 5–8 claims most worth checking, each with its source.
4. **Read and ask:** my questions get answered in chat and folded into the page (a clearer section or a new practice card).
5. **Revise** once or twice, then move to the next page.

**Source rule for this reset.** There are no ground-truth notes. The original papers and official docs are the primary source. Book notes in `inbox/rlhf/` only set the scope, so the "lose no information" rule in `web_prompt.md` does not apply to them.

**Coverage rule.** Every page teaches the standard method first (what interviewers expect), then current practice (what labs and open recipes use now). A web pass before each brief confirms the "current" list.

## Design principle

Each folder answers one question, in the order an engineer meets them on a real project:

> Should I fine-tune? → How does SFT work? → What data? → (PEFT: how to make it cheap) → How do I run and judge it? → What goes wrong? → How do I teach a specific skill?

## Structure (`src/content/docs/fine-tuning/`)

Status: `todo` / `brief` / `built` / `reviewed`.

| # | Folder | Page slug | Depth | What it teaches | Status |
|---|---|---|---|---|---|
| **Phase A** | | | | | |
| 1 | foundations | `post-training-pipeline` | overview | pretrain → SFT → preference/RL → RLVR; what each stage fixes; per-token imitation vs whole-response signal; map of the area | built |
| 2 | foundations | `sft-vs-preference-and-rl` | deep | what demonstrations, preferences and verifiable rewards can each teach; capability-by-capability table; data cost; classic failures | built |
| 3 | foundations | `when-to-fine-tune` | deep | merged decision framework + RAG vs fine-tuning: diagnose the gap, cheapest-first ladder, Ovadia evidence, RAFT, long context and caching, cost break-even, eval first | built |
| — | peft | `peft-overview` § "When full fine-tuning is still the right call" | section | replaces the planned full-fine-tuning page: LoRA Without Regret, Biderman, LR 10×, costs | built |
| 6 | sft | `instruction-tuning` | deep | concept page: base model vs assistant, why not pretrain on pairs (+ mid-training), history as limits → fixes (prompting → per-task → T0/FLAN/Super-NI → InstructGPT → Self-Instruct/Alpaca → Vicuna/Tülu 3), what SFT teaches (LIMA, Gekhman), exposure bias in depth (moved from pretraining) | built (rewritten after feedback) |
| 7 | sft | `sft-mechanics` | deep | one step end to end: chat templates (ChatML, Llama 3, Gemma, Harmony; bugs) → labels/masking → padding vs packing → loss averaging → TRL + PyTorch code. Merges the planned chat-templates, sft-loss and sft-batching pages | built |
| 7b | failure-modes | `exposure-bias-and-repetition` | deep | diagnose drift vs loops (rep-n, teacher-forced vs free gap); repetition causes (decoding, self-reinforcement, data) and fixes (decoding, data filtering, unlikelihood/DITTO); exposure-bias fixes (rejection-sampling FT, error-recovery data, on-policy distillation, RL; DFT as research); decision tree | built |
| 8 | sft | ~~`what-sft-learns`~~ | — | merged into `instruction-tuning` (what SFT teaches + exposure bias). A hands-on end-to-end project goes to `training/worked-example` instead | merged |
| 9 | sft | `continued-pretraining` | deep | CPT vs SFT; when it pays off (DAPT, Code Llama, Llemma, Meditron); LR re-warm/re-decay, replay 5–25%, LoRA vs full, redo post-training; tokenizer extension; facts-in-the-weights recipe (EntiGraph, pre-instruction-tuning, Physics 3.1, Gekhman, on-policy distillation recovery); decision tree | built |
| 9b | sft | ~~`knowledge-injection`~~ | — | merged into `continued-pretraining` as the "Teaching the model your facts" section (knowledge editing ROME/MEMIT not covered yet) | merged |
| 10 | sft | `knowledge-distillation` | deep | logit KD (temperature, T², dark knowledge; DistilBERT, Gemma 2, Llama 3.2), sequence-level KD (Kim & Rush; DeepSeek-R1-Distill vs RL), feature KD (TinyBERT) and prune+distill (Minitron), forward vs reverse KL (MiniLLM, GKD), tokenizer + licence limits; off-policy limit → on-policy page in Phase B; decision tree | built |
| 11 | data | `sft-data-sources` | deep | **rewritten 2026-12-08 in workflow order** ("Building SFT Data"): skills + eval prompts → how much per skill (moved from 12) → style guide + gold → prompts (real logs → coverage plan topics × personas × details, editable prompt builder → variety check) → answers (people core, grounded teacher, rejection sampling with a check; verifier exercise; rubric judge) → licence gate; running example = shop support assistant; methods/recipes in a closing Reference section. Old scope: prompt + response split; human (InstructGPT, LIMA, OASST, Dolly), real user logs (WildChat, LMSYS, ShareGPT), synthetic prompts (Self-Instruct filter, Evol-Instruct, Persona Hub, Magpie), synthetic responses (rejection sampling, execution/constraint verification, teacher choice), converted data, licences + provenance, Tülu 3 / SmolTalk / Llama 3 mixes, TuluTalk | rewritten, awaiting review |
| 12 | data | `sft-data-quality-and-mixing` | deep | "How much data" section moved to page 11 on 2026-12-08. Scope: dedup (exact, MinHash, SemDeDup, Llama 3), decontamination (Tülu 3 8-gram; rephrased samples + LLM decontaminator), filtering (heuristics, AlpaGasus, Llama 3 RM/judge, Deita, IFD, LESS, longest-N, judge length bias), mixing (Tülu 3 ablations, Dong amount > ratio, DMT), replay (SSR 1%) | built |
| 13 | training | `fine-tuning-hyperparameters` | deep | **rewritten 2026-12-08 in workflow order** ("Set Up, Watch and Tune an SFT Run"): defaults table + notebook's SFTConfig → run planner calculator → smoke test (mask, end-of-turn token, memory) → loss-curve shapes (FunctionPlot) + symptom table → run failures (OOM, NaN, truncation, never stops) → LR sweep (illustrative result table) → epochs + checkpoint choice → rarely-changed settings → DecisionTree → Reference (recipe table, LoRA evidence, NEFTune, 7B compute). Running example = the text-to-SQL notebook run; seed noise moved to page 14. Old scope: LR first (full vs LoRA 10×, size), epochs (Tülu 2, InstructGPT 16, LIMA 15; pick checkpoints by generation evals), effective batch + loss averaging, warmup/schedule, max length/packing, NEFTune (length explains part, not all), seed noise, worked 7B numbers, cheap LR sweep, TRL defaults (Transformers 5: warmup_steps float = ratio) | **removed 2026-12-10** (user request) |
| 14 | training | `evaluating-a-fine-tune` | deep | **revised 2026-12-08**: text-to-SQL running example; "what a test item looks like" + plan for writing 50 own questions; full error-analysis walkthrough (illustrative failure-type table); pass/fail judge prompt + judge-checking exercise (both rates); paired-comparison calculator; "Also vary the seed" section (moved from 13). Scope: eval + baselines before training; task metric + regression suite + reading outputs; splits; LLM-judge essentials (pairwise, position/length/self bias, human agreement); CIs, seed noise; checkpoint choice; harnesses; ship checklist. General judge/benchmark depth left to the `evaluation` area | **removed 2026-12-10** (user request) |
| 14b | training | `fine-tuning-end-to-end` | deep | one real text-to-SQL run (`Qwen/Qwen3.5-2B`, non-thinking; Spider train; Spider dev + ~50 own questions on the user's own DB): baselines, contamination check, memory sizing, framework table, 16-bit LoRA (fp16) with Unsloth+TRL on a Kaggle T4, monitoring, execution accuracy + MMLU regression check, bad-LR demo, rejection-sampling round, export. Notebook `notebooks/text-to-sql-sft.ipynb` written; user runs it on Kaggle and sends `results.json`; only real numbers | on hold: ask the user before writing |
| 14c | training | `diy-projects` | short | 4–5 `<details>` project boxes (task, model, dataset + licence, method, metric, judging, baseline, pitfalls, theory link); starts with routing/classification, support assistant, house-style summarization, RAFT-style QA; a box added with each capability page; no invented GPU times or scores | on hold: ask the user before writing |
| 15 | failure-modes | `fine-tuning-triage` | deep, hub | symptom → cause → fix: loss curves, template bugs, data bugs | todo |
| 16 | failure-modes | `catastrophic-forgetting` | deep | why (shared weights; drift = KL to base on the new task, RL's Razor; suppressed not erased, Kotha conjugate prompting; what makes it worse), forgetting by stage (CPT, SFT, offline pref ≈ SFT, RL low, Chen et al. SFT vs GRPO table), detect (regression suite before/after per checkpoint, gain-vs-drop curve, false alarms, KL-to-base logging code), fixes by cost (earlier ckpt/LR → LoRA (Biderman) → replay (Scialom 1%, SSR, CPT 5–25%) → weight averaging (WiSE-FT, Lin et al.; code) → on-policy (RL, iterative self-SFT, on-policy distillation from the original, PPO-ptx) → EWC/RecAdam), DecisionTree | built |
| 17 | failure-modes | `overfitting-and-memorization` | deep | three forms (overfitting the SFT set incl. Gekhman unknown facts → hallucination; regurgitation, Carlini extraction + size/duplication/context; benchmark memorization, GSM1k, Qwen2.5-Math partial prompts); validation loss weak for LLMs (InstructGPT, LIMA); stages (pretraining, CPT, SFT, DPO overfit Zephyr/IPO, RL generalizes Chu, contaminated evals); detect (generation evals + copy overlap, extraction test vs unseen baseline, canaries, partial-prompt + fresh set, Min-K%); fixes (fewer epochs → dedup/decontaminate/scrub → LoRA, NEFTune → goldfish loss → DP; output filters not a fix), DecisionTree | built |
| 18 | failure-modes | `safety-erosion` | deep | benign + harmful fine-tuning erodes safety (Qi 2023); why: forgetting of a shallow (first tokens, prefilling), concentrated (one refusal direction, ~3% weights) behaviour; aggravators (identity data, same template, decoding, no system prompt); stages table; detect (harmful + over-refusal sets, StrongREJECT/Llama Guard judge not keywords, deployment template + decoding, false alarms); fixes (PTST → safety data mix (Bianchi, over-refusal) → Safe LoRA / averaging → constrained first-token objective → provider: moderation, secret-trigger safety data, per-model evals, classifiers → open weights: TAR); what doesn't work (freezing safety neurons); DecisionTree | built |
| **Phase A2** | | | | | |
| 19 | capabilities | `tool-use` | deep | tool calls in the template; SFT for tool choice, arguments, not calling; multi-step traces; loss masking; BFCL / τ-bench; RL pointer | todo |
| 20 | capabilities | `structured-output` | deep | SFT on JSON/XML vs constrained decoding (Outlines, XGrammar, llguidance, provider APIs); cost; combining | todo |
| 21 | capabilities | `reasoning-and-thinking-modes` | deep | CoT data, `<think>`, long-CoT distillation, s1 budget forcing, hybrid thinking toggle (Qwen3), thinking budgets; RL part in alignment | todo |
| 22 | capabilities | `code-and-fim` | medium | code data, FIM (PSM/SPM), execution-based eval | todo |
| 23 | capabilities | `multilingual` | medium | language gap, tokenizer fertility, CPT + SFT mix | todo |
| 24 | capabilities | `small-models` | medium | SLM vs LLM choice, distilling into small models | todo |

`peft/` is done and stays unchanged.

## Standard vs current, per folder

| Folder | Standard | Current / popular |
|---|---|---|
| foundations | InstructGPT 3 stages (SFT → RM → PPO); prompt → RAG → FT ladder | Tülu 3 / DeepSeek-R1 pipelines (SFT → DPO → RLVR), multi-stage RL plus distillation, on-policy distillation |
| sft | next-token CE with prompt masking; FLAN-style multitask | packing with correct masks; loss averaging; NEFTune; LIMA-style curated sets; TRL `SFTTrainer` |
| data | human demonstrations; Self-Instruct; Alpaca | Evol-Instruct; persona synthesis; rejection-sampled teacher traces; LLM-judge filtering; decontamination; Tülu 3 / SmolTalk mixes |
| training | LR, epochs, batch, warmup, cosine | LoRA vs full-FT LR gap; length bucketing; TRL / Axolotl / Unsloth / LLaMA-Factory |
| failure-modes | overfitting, forgetting, replay | benchmark-regression measurement; "RL forgets less"; safety erosion; new-knowledge hallucination |
| tool-use | Toolformer, ReAct, function-calling SFT | native tool tokens (Llama 3 / Qwen / Hermes), parallel calls, MCP schemas, BFCL / τ-bench, agentic RL |
| structured-output | SFT on JSON; JSON mode | grammar-constrained decoding, structured-output APIs, quality cost of constraints |
| reasoning | CoT prompting; CoT distillation | long-CoT distillation, s1 budget forcing, hybrid thinking, thinking budgets, RLVR |
| others | FIM, multilingual CPT, KD | repo-level code data, execution feedback, tokenizer extension, SLM distillation |

## Phase B: RLHF (`src/content/docs/alignment/`)

Approved 2026-12-10. Folders answer: Why RL after SFT? → How does RL work on an LLM? → Where does the reward come from? → Which algorithm? → Reasoning models and real runs.

| # | Folder | Page slug | Depth | What it teaches | Status |
|---|---|---|---|---|---|
| B1 | foundations | `why-learn-from-feedback` | overview | what aligned means (HHH); why next-token, metrics (spec gaming) and demonstrations miss it; judging vs specifying (Christiano, Askell); evidence timeline (Ziegler → Stiennon → InstructGPT → HH → CAI → RLVR); sources of feedback; limits (alignment tax, helpful vs harmless, reward hacking, sycophancy, scalable oversight). Links back to `post-training-pipeline` / `sft-vs-preference-and-rl` for SFT's limits instead of repeating them | built |
| B2 | foundations | `rl-for-llms` | deep | RL mapping (policy, state, action, episode, reward); bandit vs token view; differences from classic RL; KL-regularized objective, per-token penalty, β values, adaptive controller; optimal policy π_ref·exp(r/β)/Z and why Z blocks it; loop and models in memory | built |
| B3 | foundations | `policy-gradients` | deep | log-derivative trick, REINFORCE, softmax example; baseline unbiasedness and variance (364× example); baselines: moving average, RLOO, GRPO, value model + GAE; Ahmadian evidence; why PPO next | built |
| B4 | rewards | `reward-models` | deep | Bradley-Terry RM, architecture, loss, accuracy, RewardBench, ORMs | todo |
| B5 | rewards | `process-reward-models` | medium | PRM vs ORM, PRM800K, Math-Shepherd, use at inference | todo |
| B6 | rewards | `preference-data` | deep | collecting pairs, guidelines, biases, open datasets | todo |
| B7 | rewards | `ai-feedback` | medium | RLAIF, Constitutional AI, rubrics, LLM judges as reward | todo |
| B8 | rewards | `verifiable-rewards` | medium | exact match, unit tests, format rewards, partial credit, reward design | todo |
| B9 | rewards | `reward-hacking` | deep | over-optimization (Gao), length bias, sycophancy, KL and other controls, RM ensembles | todo |
| B10 | methods | `ppo-rlhf` | deep | clipped objective, value model, 4 models, KL in reward, PPO-ptx | todo |
| B11 | methods | `grpo` | deep | group baseline; RLOO, Dr. GRPO, DAPO, GSPO, CISPO | todo |
| B12 | methods | `dpo` | deep | derivation, implicit reward, β, failure modes | todo |
| B13 | methods | `dpo-variants` | medium | IPO, KTO, ORPO, SimPO | todo |
| B14 | methods | `rejection-sampling` | medium | best-of-N, RS fine-tuning, Llama 2 loop | todo |
| B15 | methods | `on-policy-distillation` | medium | RL with a teacher; GKD, Thinking Machines, Qwen3 | todo |
| B16 | practice | `rlvr-and-reasoning-models` | deep | R1 / R1-Zero, length growth, RL vs inference-time scaling, distillation vs RL | todo |
| B17 | practice | `rl-training-in-practice` | deep | loss aggregation, async RL, truncated IS, entropy collapse, monitoring, frameworks | todo |
| B18 | practice | `choosing-an-alignment-method` | comparison | PPO vs GRPO vs DPO vs RS; recipes; DecisionTree | todo |
| B19 | practice | `alignment-qna` | hub | interview question bank | todo |

Build order: B1 → B2 → B3 → B4 → B6 → B7 → B10 → B9 → B12 → B13 → B14 → B11 → B8 → B5 → B16 → B15 → B17 → B18 → B19.

After Phase B, add RL sections to `tool-use` and `reasoning-and-thinking-modes` that link to the alignment pages.

## Material to use later

- `inbox/extra_content.md` (from Ovadia et al. 2024, which cites Wang et al.'s taxonomy):
  - **The three-students analogy**: textbook only during the test (RAG) vs studied beforehand (fine-tuning) vs lost access (closed book). Use as the opening of `knowledge-injection`, or as a refresher there.
  - **What "knowing a fact" means**: answering accurately and consistently about it, and telling true from false statements about it. Use in `what-sft-learns` and `knowledge-injection` (that's how closed-book recall should be evaluated).
  - **Five causes of factual errors** (Wang et al.): domain knowledge deficit, outdated information, "immemorization" (rare facts not retained; Kandpal et al. 2023), forgetting (catastrophic forgetting after fine-tuning), reasoning failure (has the fact but can't use it; reversal curse, Berglund et al. 2023). Map them onto fixes: deficit/outdated → RAG or CPT; immemorization → repetition and paraphrase; forgetting → `failure-modes/catastrophic-forgetting`; reasoning failure → skill gap (SFT/RL). Use in `knowledge-injection`, and as a cross-link from `when-to-fine-tune`'s gap table if useful.

  - **For `training/fine-tuning-hyperparameters`** (verified 2026-12-06, removed from the first instruction-tuning draft):
    - Tülu 3 SFT: 8B LR 5e-6 (with sum loss), 70B 2e-6; 2 epochs; effective batch 128; max length 4,096; linear schedule, warmup ratio 0.03; 939,344 prompts; 32 GPUs × ~6 h (8B), 64 GPUs × ~50 h (70B). "Training for longer did not yield further improvements."
    - Tülu 3 seeds (Table 14, from a summary, re-verify): 70B seeds gave 70.0–72.6 average; 8B 59.8–60.1.
    - TRL SFTConfig defaults: LR 2e-5 (vs 5e-5 in TrainingArguments), 3 epochs, batch 8/device, max_length 1024, linear, gradient checkpointing on, bf16 on; adapters ~1e-4.
    - InstructGPT SFT: 16 epochs, cosine decay, residual dropout 0.2; overfit validation loss after 1 epoch but more epochs improved RM score and human preference → choose checkpoints by generation evals.
    - NEFTune: noise α/√(Ld)·U(−1,1) on embeddings, α 5–15; LLaMA-2-7B AlpacaEval: Alpaca 29.79→64.69, Evol-Instruct 70.34→79.60, ShareGPT 68.74→76.28, OpenPlatypus 62.00→70.61; OpenLLM scores unchanged; outputs ~3× longer (375→1,062 chars on Alpaca); authors lack a conclusive explanation. TRL flag `neftune_noise_alpha`.
    - LIMA training: 15 epochs, LR 1e-5, batch 32 (65B).

## Redirects (add only when the target page exists)

| Old URL | New URL |
|---|---|
| `/fine-tuning/foundations/capability-gap-diagnosis/`, `fine-tuning-decision-framework/`, `rag-vs-fine-tuning/` | `/fine-tuning/foundations/when-to-fine-tune/` (done) |
| `/fine-tuning/foundations/full-fine-tuning/` | `/fine-tuning/peft/peft-overview/` (done) |
| `/fine-tuning/foundations/catastrophic-forgetting/` | `/post-training/failure-modes/catastrophic-forgetting/` |
| `/fine-tuning/objectives/instruction-tuning/` | `/fine-tuning/sft/instruction-tuning/` | done |
| `/fine-tuning/objectives/chat-templates/` | `/fine-tuning/sft/sft-mechanics/` | done |
| `/pretraining/objectives/exposure-bias/` | `/fine-tuning/sft/instruction-tuning/#exposure-bias-training-on-perfect-text-generating-from-your-own` | done |
| `/fine-tuning/objectives/domain-adaptation/` | `/fine-tuning/sft/continued-pretraining/` |
| `/fine-tuning/objectives/knowledge-distillation/` | `/fine-tuning/sft/knowledge-distillation/` |
| `/fine-tuning/objectives/sft-data-preparation/` | `/fine-tuning/data/sft-data-quality-and-mixing/` |
| `/fine-tuning/objectives/tool-calling/` | `/post-training/capabilities/tool-use/` |
| `/fine-tuning/objectives/structured-output/` | `/post-training/capabilities/structured-output/` |
| `/fine-tuning/objectives/reasoning-training/` | `/post-training/capabilities/reasoning-and-thinking-modes/` |
| `/fine-tuning/objectives/code-models/`, `fill-in-the-middle/` | `/post-training/capabilities/code-and-fim/` |
| `/fine-tuning/objectives/multilingual/` | `/post-training/capabilities/multilingual/` |
| `/fine-tuning/objectives/slm-training/`, `llm-vs-slm/` | `/post-training/capabilities/small-models/` |
| `/fine-tuning/objectives/refusal-calibration/` | alignment over-optimization page (Phase B) |
| `/fine-tuning/hyperparameters/fine-tuning-hyperparameters/` | `/fine-tuning/training/fine-tuning-hyperparameters/` | removed 2026-12-10 with the page |
| `/fine-tuning/diagnostics/fine-tuning-triage/` | `/post-training/failure-modes/fine-tuning-triage/` |

## Decisions

- 2026-12-06: foundations kept to 3 pages so learners reach SFT quickly. Decision framework and RAG vs fine-tuning merged into `when-to-fine-tune`; no full-fine-tuning page (covered as a section of the PEFT overview).

- 2026-12-06: exposure bias belongs with SFT. When page 8 is built, move `pretraining/objectives/exposure-bias` into `fine-tuning/sft/` (or merge it into `what-sft-learns`), add a redirect, and update links (`post-training-pipeline`, `sft-vs-preference-and-rl`, and any pretraining pages that link it).

- 2026-12-06: approved. When page 13 is built, change `related` in `peft/lora.mdx` and `peft/rslora.mdx` from `fine-tuning/hyperparameters/fine-tuning-hyperparameters` to `fine-tuning/training/fine-tuning-hyperparameters` (the only allowed PEFT edit).
- 2026-12-06: SFT section restructured after feedback: `instruction-tuning` = concept (history as limits → fixes, why not pretrain on pairs, what SFT teaches, exposure bias); `sft-mechanics` = one step end to end. `chat-templates`, `sft-loss`, `sft-batching`, `what-sft-learns` merged into these. Exposure-bias page moved (deleted from pretraining, redirect added). Hyperparameter content parked under Material to use later. Code ligatures disabled site-wide so tokens like `<|im_end|>` render exactly.
- 2026-12-06: after feedback, exposure bias and repetition got their own deep page (`failure-modes/exposure-bias-and-repetition`); instruction-tuning keeps the concept only. Test-yourself and practice rewritten as interview questions on all SFT pages. Old exposure-bias URL now redirects to the new page.
- 2026-12-06: user moved `exposure-bias-and-repetition` to `failure-modes/` (it is a failure mode, not SFT mechanics). Redirects from the pretraining and short-lived sft URLs.
- 2026-12-07: built `sft/continued-pretraining` with the knowledge recipe as a section (9b merged). Sidebar group `sft` renamed "Training methods". Distillation split agreed: `sft/knowledge-distillation` (SFT types) now, `alignment/…/on-policy-distillation` in Phase B. Redirect `/fine-tuning/objectives/domain-adaptation/` → continued-pretraining.
- 2026-12-07: **forward links instead of stub pages.** Pages link to the final URLs of planned pages now; `node scripts/check-concepts.mjs --pending` reports them as warnings, which disappear when the target is built. No placeholder pages, no back-editing. Open forward links: `sft-data-sources` → `data/sft-data-quality-and-mixing`, `capabilities/tool-use`, `capabilities/code-and-fim`, `capabilities/reasoning-and-thinking-modes`.
- 2026-12-07: built `data/sft-data-sources`. Code/agent data and reasoning traces (OpenThoughts) kept to pointers; depth goes to the capability pages. Filtering, decontamination and mixing left for `sft-data-quality-and-mixing` (next). Material for it: Tülu 3 decontamination (8-gram, >50% test tokens, >2% of eval → remove; removal rates), Llama 3 filtering (topic classifier, RM top quartile or Llama judge, Instag difficulty, RoBERTa semantic dedup), TuluTalk recipe (Magpie tags, 808k), Re-Wild.
- 2026-12-07: built `training/fine-tuning-hyperparameters`. Redirect from the old hyperparameters URL added; `related` updated in lora, rslora, adamw, learning-rate-schedules, early-stopping; variants-check updated (redirect + 22 tick boxes). Next: `training/evaluating-a-fine-tune` (brief first).
- 2026-12-08: built `training/evaluating-a-fine-tune` (baselines, dev/unseen split, task metric, regression suite with same chat template, reading outputs, LLM-judge biases + human check, error bars + paired test, checkpoint choice, ship DecisionTree, swap-order judge code). variants-check now 23 tick boxes. Next: `training/fine-tuning-end-to-end` (brief + notebook first).
- 2026-12-10: **removed the `fine-tuning/training/` folder** at the user's request (they didn't like how the hyperparameters and evaluating pages were written and found them unnecessary). Deleted both pages, their snippets (`src/snippets/evaluation/`, `src/snippets/sft-training/`), their `concepts.yaml` entries, the redirect, the variants-check redirect line (tick boxes now 21), and every link and `related` entry to them. The style rules written for those rewrites were removed too. Pages 14b/14c (end-to-end, diy-projects) are on hold: ask the user before writing anything in `training/`. `notebooks/text-to-sql-sft.ipynb` is kept for now.
- 2026-12-10: **new area `post-training` ("Post-training: problems & skills") with topics `failure-modes` and `capabilities`**, moved out of `fine-tuning` because failure modes and capabilities span SFT, preference tuning and RL (some need all three as one pipeline). Rows 7b and 15–24 now live under `/post-training/…`. Moved `exposure-bias-and-repetition` there (redirect from the old URL); the full exposure-bias theory moved into it from `sft/instruction-tuning` (that page keeps a short summary + link), plus a new "where each failure comes from in the pipeline" section. Each failure/capability page should cover every stage that causes or fixes it, linking forward to alignment pages where needed. Order agreed: all failure modes and capabilities now.
- 2026-12-10: built `post-training/failure-modes/catastrophic-forgetting` (same shape as exposure bias: why → stages → detect → fixes → decide). variants-check tick boxes now 22. Open forward link: `safety-erosion`. Unverified from summaries only: Chen et al. Table 1 units, Ibrahim 5%/25% (Fig. 1 caption), Kotha safety-table model labels.
- 2026-12-10: built `post-training/failure-modes/overfitting-and-memorization` (same shape as the other two; depth raised from high-level to deep to match). variants-check tick boxes now 23. Concept aliases avoid `overfitting`/`memorization` (owned by `foundations/regularization/overfitting-underfitting`) and `benchmark contamination` (owned by `sft-data-quality-and-mixing`). From summaries only, re-verify: InstructGPT SFT overfitting quote (HTML text cut off before §3.5; matches the 2026-12-06 check), Chu et al. rule-variant numbers (+11.0 / −79.5, +3.5 / −8.1), Carlini 2023 duplication trend (no slope given). Next: `safety-erosion`.
- 2026-12-10: built `post-training/failure-modes/safety-erosion` (same shape; deep). variants-check tick boxes now 24; the forward link from `catastrophic-forgetting` now resolves. Kept to measuring and defending (no attack recipes). One research agent was stopped by safeguards, so He et al. 2024 (benign data that breaks safety), Betley et al. 2025 (emergent misalignment), Lermen et al. 2023 and Zhan et al. 2023 are **not** on the page; user decided to leave them out. From summaries only, re-verify: Qi 2023 Llama-2 numbers (not used), Qi 2023 safety-data mixing numbers (not used), Arditi ablation numbers (not used), TAR limits (paraphrased), XSTest Llama-2-70b 38% + 21.6% (verbatim), Lyu GSM8K table cell alignment. Next: `fine-tuning-triage` hub.
- 2026-12-10: **put on hold** (user request): `fine-tuning-triage` hub, all capabilities pages (rows 19–24), the pending redirects (`/fine-tuning/foundations/catastrophic-forgetting/`, triage, objectives → capabilities), and the verify lists of today's pages. Moving to Phase B (alignment); structure proposed in chat, awaiting approval.
- 2026-12-10: **Phase B started.** Deleted the old-format `alignment/foundations/why-alignment` (redirect → `why-learn-from-feedback`; 5 links repointed in post-training-pipeline, sft-vs-preference-and-rl, instruction-tuning, safety-erosion). Built B1–B3. Decision: B1 takes the alignment angle and links back to the fine-tuning foundations pages for SFT's limits. variants-check tick boxes now 27. Lesson: `astro check` doesn't compile MDX: `<1%` in a table broke B1 (found via dev logs); and `<NoLink>` isn't importable in pages, so reword instead. The auto-linker links lowercase "zero" → ZeRO and "queries" → attention site-wide (worked around on these pages only). Verify list completed the same day: Ahmadian's "up to 4 models" quote and Table 1 confirmed verbatim; the "3.2% to 20.3%" margin turned out to be **vanilla policy gradient** vs PPO, not REINFORCE-style methods in general, so `policy-gradients` was corrected and now shows the RLOO/PPO/DPO win-rate table; GRPO advantage wording, InstructGPT Eq. 2 structure (and "For 'PPO' models, γ is set to 0"), Kool et al. title (via Ahmadian's reference list; DeepRLStructPred@ICLR 2019 workshop) and the Williams 1992 DOI (Crossref: Machine Learning 8(3–4), 229–256) all confirmed. Not used, still unverified: Sharma PM percentages, Bai HH dataset size. Next: B4 `reward-models`.
- 2026-12-08: page 3 decisions: model `Qwen/Qwen3.5-2B` (newest Qwen family with a small size; non-thinking by default; Apache-2.0), 16-bit LoRA in fp16 (Unsloth advises against QLoRA for Qwen3.5), Kaggle T4, our own execution-match scorer. User downloads Spider and writes their own 50 questions (guided); I only wrote `notebooks/text-to-sql-sft.ipynb` and tested its CPU helpers. Waiting for the user's `results.json`.
- 2026-12-07: training folder agreed (plan file approved): 4 pages in order hyperparameters → evaluating → end-to-end (tooling folded in; real Colab/Kaggle run by the user) → diy-projects (separate page, so untested recipes don't mix with real results and boxes only cover taught topics). Redirect `/fine-tuning/hyperparameters/fine-tuning-hyperparameters/` → training; update `related` in lora, rslora, adamw, learning-rate-schedules, early-stopping.
- 2026-12-07: built `data/sft-data-quality-and-mixing`. Replay kept short with a forward link to `failure-modes/catastrophic-forgetting`. Open forward links from it: `catastrophic-forgetting`, `training/fine-tuning-hyperparameters`. Next: page 13 `training/fine-tuning-hyperparameters` (use the parked hyperparameter material; update `related` in `peft/lora.mdx` and `peft/rslora.mdx`).
- 2026-12-07: built `sft/knowledge-distillation`. Redirect `/fine-tuning/objectives/knowledge-distillation/` → it; kl-divergence, label-smoothing and softmax links repointed. Next: data section (`sft-data-sources`).
