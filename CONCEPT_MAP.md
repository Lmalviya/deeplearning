# Concept Map — inbox → one page per concept

Status: **Step 1 draft, waiting for your approval.** Nothing in `src/` or `inbox/` has been changed yet.

## 0. What is in the inbox

| Folder | Files | Words | What it is |
|---|---|---|---|
| `Fine_Tuning/` (FT) | 57 | ~105k | Course: PEFT, objectives, alignment, multimodal, eval, case studies, AWS, inference, supplementals |
| `LLM_Training/` (LT) | 74 (+20 empty) | ~85k | Course: pretraining objectives, training systems, hyperparameters, diagnosis, fine-tuning, alignment, HPO, interview labs |
| `Issues_and_Debugging/` (ID) | 9 | ~16k | Training failure modes (symptom → diagnosis → fix) and 8 debugging scenarios |
| `re/` (RE) | 37 | ~75k | Deep dives: attention & KV-cache reduction, positional encodings, linear attention, quantization, losses, normalization, optimizers, regularization, metrics |
| `llm_basic/` (NB) | 10 notebooks + 66 images | ~36k (markdown cells) | BoW/TF-IDF, word2vec, GloVe/FastText, tokenization, attention, positional embeddings, BERT/SBERT, DeBERTa, LLaMA/Mistral/MoE |
| root | 2 | ~3k | `deep_learning_topics_index.md`, `llm_and_gen_ai.md`: roadmap checklists, not content |

**Duplicates and non-content files**

- `LLM_Training/Chapter_08 copy 3/` and `Chapter_08 copy 4/` (20 files) are **empty (0 bytes)**. They will be archived and nothing will be built from them.
- `llm_basic/04_tranformer.ipynb` holds one line ("Transformer (read any of them)"), so there is nothing to merge from it.
- Index and roadmap files (`FT/Index.md`, `LT/index.md`, `LT/index2.md`, `RE/.../kv_cache_reduce/index.md`, `RE/.../positional_encodings/README.md`, `ID/index.md`, and the two root checklists) are tables of contents. I use them to set the learning order and to find gaps, not as page content. Useful prose in them (the "debugging philosophy" in `ID/index.md`, the evolution timeline in the positional-encodings README, the comparison tables) is merged into the pages it belongs to.
- `FT/lesson_writing_guidelines.md` is an authoring guide. Its rules go into the `ml-notes-site` skill and style guide, not into a page.
- Numbering mismatch to be aware of: `LT/01_PreTraining/` lessons are titled "Chapter 2"; `LT/Chapter_05`–`10` follow the "v3" numbering in `index2.md`.

**How this map was built:** I extracted the H1–H3 outline of all 195 non-empty files (including the markdown cells of the notebooks) and read the overlapping sections where I needed to. Each concept's sources are read in full when its page is written (Step 2).

**Gaps in the courses themselves** (listed in the indexes but no files exist): FT Part 1 (foundations), Part 2 (data preparation), Part 4 (full fine-tuning), Part 12 (distributed training); LT Chapter 0 (foundations) and Chapter 1 (pretraining data). Where another file already covers the topic, it is used. The rest appear below as missing concepts.

---

## 1. Site hierarchy and learning order

Areas are listed in the recommended learning order. Within each topic, pages are in reading order.

```
1. foundations      math · losses · optimization · normalization · regularization · building-blocks · numerics
2. nlp              text-representation · tokenization · encoder-models
3. transformers     attention · position · efficient-attention · long-context-attention · architecture
4. pretraining      objectives · systems · scaling · hyperparameters · diagnostics
5. fine-tuning      foundations · peft · objectives · hyperparameters · diagnostics
6. alignment        foundations · rewards · methods · practice
7. evaluation       training-metrics · benchmarks · judging · design
8. inference        bottlenecks · serving · quantization · decoding
9. multimodal       vision · training · audio-video
10. mlops           aws
11. debugging       methodology · data · training · infra
12. playbooks       end-to-end case studies
```

Page path = `src/content/docs/<area>/<topic>/<concept>.mdx`. Source codes: **FT** = `inbox/Fine_Tuning`, **LT** = `inbox/LLM_Training`, **ID** = `inbox/Issues_and_Debugging`, **RE** = `inbox/re`, **NB** = `inbox/llm_basic`. `§` = section inside a file. **★** = new page for a missing concept (see §3).

---

## 2. Concept → sources → page

### 2.1 foundations

| Concept | Sources (file § section) | Page |
|---|---|---|
| Distance & similarity metrics (L1/L2 norms, Euclidean, dot product, cosine, normalization link) | RE/distance.md (all) | `foundations/math/distance-and-similarity` |
| Cosine similarity pitfalls (gauge freedom, anisotropy, no universal threshold) | RE/cosine_similarity_issues.md (all); NB/05_bert_and_sbert § "Problem in BERT Model" (anisotropy image) | `foundations/math/cosine-similarity-pitfalls` |
| ★ SVD & low-rank approximation | — (core missing) | `foundations/math/svd-low-rank` |
| Entropy, cross-entropy & NLL (incl. BCE, softmax-CE, log-sum-exp, CrossEntropyLoss vs NLLLoss, MLE view) | RE/Loss_functions/Chapter_2 §1–4; Chapter_1 §5; Chapter_1a §C; LT/01_PreTraining/lesson_01 §4–5 (LM loss) | `foundations/losses/cross-entropy` |
| KL divergence (incl. forward vs reverse, JSD, KL penalty, per-token KL, β) | RE/Loss_functions/Chapter_1 §6; FT/6_Alignment/Lesson_6_3 (all); LT/Chapter_09/lesson_06 §1 | `foundations/math/kl-divergence` |
| Regression losses (MSE, MAE, Huber, RMSE, subgradients, convergence) | RE/Loss_functions/Chapter_1 §1–4,7–8; Chapter_1a §A,B,D | `foundations/losses/regression-losses` |
| Label smoothing | RE/Loss_functions/Chapter_2 §5 | `foundations/losses/label-smoothing` |
| Class imbalance (problem + weighted loss + focal loss + resampling) | RE/Loss_functions/Chapter_2 §6–7, §9; ID/02_data §B2 | `foundations/losses/class-imbalance` |
| Dice & IoU loss | RE/Loss_functions/Chapter_2 §8 | `foundations/losses/dice-iou-loss` (short) |
| Gradient descent, SGD & momentum (batch/mini-batch, Nesterov) | RE/Optimizer/Chapter_1 §1–3 | `foundations/optimization/sgd-and-momentum` |
| AdaGrad & RMSProp | RE/Optimizer/Chapter_1 §4–5 | `foundations/optimization/adagrad-rmsprop` |
| Adam (incl. bias correction, **optimizer state memory**) | RE/Optimizer/Chapter_1 §6, §8–11; ID/01_optimization §A6 | `foundations/optimization/adam` |
| AdamW & weight decay (decoupled decay, symptom tables) | RE/Optimizer/Chapter_1 §7; LT/Chapter_04/lesson_01 §3–4; RE/Regularization §2; ID/04_regularization §D4; LT/Chapter_04/lesson_06 §2–3 | `foundations/optimization/adamw` |
| Learning-rate schedules (warmup, cosine, WSD, LR misconfiguration) | LT/Chapter_03/lesson_05 (all); ID/01_optimization §A1; LT/Chapter_04/lesson_06 §1 | `foundations/optimization/learning-rate-schedules` |
| Batch size, linear scaling rule & tokens-per-step (sharp minima, gradient noise) | LT/Chapter_03/lesson_06 (all); ID/01_optimization §A2, §A8; ID/08_debugging Scenario 6 | `foundations/optimization/batch-size-scaling` |
| Vanishing & exploding gradients (gradient clipping) | ID/01_optimization §A3–A4; ID/03_architecture §C1 (RNN case) | `foundations/optimization/vanishing-exploding-gradients` |
| Weight initialization | ID/01_optimization §A5 | `foundations/optimization/weight-initialization` |
| Loss landscape pathologies (saddles, plateaus, ill-conditioning) | ID/01_optimization §A7 | `foundations/optimization/loss-landscape` |
| Batch normalization | RE/Normalization/Chapter_1 §1, §6–8; NB/06 § "Generation 1" | `foundations/normalization/batch-norm` |
| Layer normalization | RE/Normalization/Chapter_1 §2; NB/06 § "Generation 2" | `foundations/normalization/layer-norm` |
| RMSNorm (incl. pRMSNorm, ε) | RE/Normalization/Chapter_1 §5; NB/06 § RMSNorm (all) | `foundations/normalization/rmsnorm` |
| Instance & group normalization | RE/Normalization/Chapter_1 §3–4 | `foundations/normalization/group-instance-norm` |
| Pre-LN vs Post-LN | RE/Normalization/Appendix (all); Chapter_1 §2 "Pre-LN vs Post-LN"; NB/06 § "Pre-Norm Placement"; ID/03_architecture §C4 | `foundations/normalization/pre-ln-vs-post-ln` |
| Bias–variance trade-off | RE/Regularization §1 | `foundations/regularization/bias-variance` |
| L1, L2 & elastic net | RE/Regularization §2–4 | `foundations/regularization/l1-l2-elastic-net` |
| Dropout & inverted dropout | RE/Regularization §5–6; ID/04_regularization §D3 | `foundations/regularization/dropout` |
| Early stopping | RE/Regularization §7; LT/Chapter_08/lesson_05 §1 | `foundations/regularization/early-stopping` |
| Overfitting & underfitting (incl. capacity, over-parameterization) | ID/04_regularization §D1–D2; ID/03_architecture §C5–C6; RE/Regularization §8; FT/8_Model_Evaluation/Lesson_8_5 §1 | `foundations/regularization/overfitting-underfitting` |
| Softmax (existing demo page) | existing `deep-learning/softmax.mdx`; RE/Loss_functions/Chapter_2 §4 "Softmax" | `foundations/building-blocks/softmax` |
| GLU & SwiGLU | NB/06 § SwiGLU (all) | `foundations/building-blocks/swiglu` |
| ★ Activation functions (ReLU, GELU, Swish) | partial: NB/06 § "Comparison: ReLU → GELU → GLU → SwiGLU" | `foundations/building-blocks/activation-functions` (stub) |
| ★ Residual connections | partial: LT/Chapter_03/lesson_01 §5; RE/Normalization/Appendix § "Residual" | `foundations/building-blocks/residual-connections` (stub) |
| ★ Backpropagation & autograd | partial: LT/Chapter_03/lesson_01 §6 | `foundations/building-blocks/backpropagation` (stub) |
| Floating-point formats (FP32, FP16, BF16, TF32, INT8/INT4 ranges) | FT/Supplemental/Supp_Floating_Point_Formats §1–3, §7–8; RE/Quantization/Lesson_2 (all) | `foundations/numerics/floating-point-formats` |
| Mixed-precision training (loss scaling, master weights, FP16 vs BF16) | LT/Chapter_03/lesson_02 (all); FT/Supplemental/Supp_Floating_Point_Formats §4–6; ID/05_llm_transformer §E3 | `foundations/numerics/mixed-precision-training` |
| Classification metrics (precision, recall, F1, ROC-AUC, PR-AUC) | RE/clasic_metric.md (all) | `evaluation/training-metrics/classification-metrics` |

### 2.2 nlp

| Concept | Sources | Page |
|---|---|---|
| One-hot, bag of words & TF-IDF | NB/01_bow_tfidf (all) | `nlp/text-representation/bow-tfidf` |
| Word2Vec (skip-gram, CBOW, negative sampling) | NB/02_word2vec (all) | `nlp/text-representation/word2vec` |
| GloVe | NB/03_glove_fasttext §1 | `nlp/text-representation/glove` |
| FastText | NB/03_glove_fasttext §2 | `nlp/text-representation/fasttext` |
| Subword tokenization (BPE, byte-level BPE, WordPiece, Unigram/SentencePiece, fertility, tokenization bugs) | NB/03_tokenisation (all); LT/Chapter_05/lesson_02 §2 (fertility); LT/Chapter_05/lesson_08 §2; ID/02_data §B6 | `nlp/tokenization/subword-tokenization` |
| BERT (architecture, MLM link, CLS embedding problem) | NB/05_bert_and_sbert § "BERT Model Architecture" | `nlp/encoder-models/bert` |
| Sentence-BERT (siamese, pooling, triplet/contrastive/MNR loss) | NB/05_bert_and_sbert § SBERT (all) | `nlp/encoder-models/sentence-bert` |
| DeBERTa (disentangled attention) | NB/05_deBerta (all) | `nlp/encoder-models/deberta` |

### 2.3 transformers

| Concept | Sources | Page |
|---|---|---|
| Scaled dot-product attention (existing demo page, merged) | existing `deep-learning/attention-mechanism.mdx`; RE/kv_cache_reduce/Lesson_1_1 (all); NB/04_attention § Self-Attention, § Time Complexity | `transformers/attention/scaled-dot-product-attention` |
| Attention masking (causal, padding, combined) | RE/kv_cache_reduce/Lesson_1_2 (all); NB/04_attention § Masked Attention | `transformers/attention/attention-masking` |
| Multi-head attention | RE/kv_cache_reduce/Lesson_1_3 (all); NB/04_attention § MHA | `transformers/attention/multi-head-attention` |
| Cross-attention | RE/kv_cache_reduce/Lesson_2_1 (all); NB/04_attention § Cross-Attention | `transformers/attention/cross-attention` |
| Attention collapse | ID/03_architecture §C2; ID/08_debugging Scenario 7 | `transformers/attention/attention-collapse` |
| Why positional encoding (permutation invariance, absolute vs relative) | RE/positional_encodings/Lesson_1; README § timeline & comparison table; NB/04_positional_embedding § intro | `transformers/position/positional-encoding` |
| Sinusoidal positional encoding | RE/positional_encodings/Lesson_2; NB/04_positional_embedding § Sinusoidal, § "Infinitely Long" | `transformers/position/sinusoidal-pe` |
| Learned absolute positional embeddings | RE/positional_encodings/Lesson_3; NB/04_positional_embedding § Learnable | `transformers/position/learned-pe` |
| Relative position bias (Shaw, T5 buckets) | RE/positional_encodings/Lesson_4 | `transformers/position/relative-position-bias` |
| ALiBi | RE/positional_encodings/Lesson_5; NB/04_attention § ALiBi | `transformers/position/alibi` |
| RoPE | RE/positional_encodings/Lesson_6; NB/04_positional_embedding § "RoPE — Limitations"; LT/01_PreTraining/lesson_05 §2 | `transformers/position/rope` |
| RoPE context extension (PI, NTK-aware, YaRN, LongRoPE, base scaling) | RE/positional_encodings/Lesson_7; NB/04_positional_embedding § RoPE Extensions; LT/01_PreTraining/lesson_05 §3–6; ID/03_architecture §C3 | `transformers/position/rope-extensions` |
| KV cache (memory formula, prefill/decode, KV quantization, eviction) | RE/kv_cache_reduce/Lesson_2_2; FT/11_Inference/Lesson_11_2 §1–2; NB/04_attention § KV Cache | `transformers/efficient-attention/kv-cache` |
| MQA & GQA (incl. MHA→GQA uptraining, low-rank view) | RE/kv_cache_reduce/Lesson_2_3; FT/11_Inference/Lesson_11_2 § GQA; NB/04_attention § MQA, § GQA, § "Key Sharing via Matrix Expansion" | `transformers/efficient-attention/mqa-gqa` |
| Multi-head latent attention (MLA, absorption trick, decoupled RoPE) | RE/kv_cache_reduce/Lesson_3_1; NB/04_attention § MLA … § Decoupled RoPE | `transformers/efficient-attention/multi-head-latent-attention` |
| FlashAttention 1/2/3 & Flash-Decoding (tiling, online softmax) | RE/kv_cache_reduce/Lesson_3_2; FT/11_Inference/Lesson_11_6; NB/04_attention § Flash Attention | `transformers/efficient-attention/flash-attention` |
| Sliding-window attention & rolling-buffer KV cache (incl. prefill chunking) | NB/06 § Sliding Window Attention (Parts 1–3); RE/kv_cache_reduce/Lesson_2_2 § "Sliding Window"; RE/linear_time_complexity/04_lesson §2–3 | `transformers/long-context-attention/sliding-window-attention` |
| Sparse attention patterns & BigBird | RE/kv_cache_reduce/Lesson_3_3 § patterns, § BigBird, § "The Gap" | `transformers/long-context-attention/sparse-attention` |
| Longformer | RE/linear_time_complexity/04_lesson; RE/kv_cache_reduce/Lesson_3_3 § Longformer | `transformers/long-context-attention/longformer` |
| DeepSeek sparse attention (NSA, DSA, lightning indexer) | RE/kv_cache_reduce/Lesson_3_3 § NSA … § NSA Training; NB/04_attention § "From MLA to Sparse Attention" … § "Training the Lightning Indexer" | `transformers/long-context-attention/deepseek-sparse-attention` |
| Attention sinks & StreamingLLM | RE/kv_cache_reduce/Lesson_3_3 § Attention Sinks; Lesson_2_2 § "KV Eviction" | `transformers/long-context-attention/attention-sinks` |
| Linear attention (kernel trick, causal recurrence) | RE/linear_time_complexity/01_lesson | `transformers/long-context-attention/linear-attention` |
| Performer (FAVOR+) | RE/linear_time_complexity/02_lesson | `transformers/long-context-attention/performer` |
| Linformer | RE/linear_time_complexity/03_lesson | `transformers/long-context-attention/linformer` |
| Transformer architecture & decoder-block forward/backward (existing stub, merged) | existing `deep-learning/transformers.mdx`; LT/Chapter_03/lesson_01 (all); NB/assets/transformer_arch.png | `transformers/architecture/transformer` |
| Architecture families (decoder-only, encoder-only, encoder-decoder, prefix-LM: when to choose which) | LT/01_PreTraining/lesson_03 §1–3, §5; LT/01_PreTraining/lesson_06 (all) | `transformers/architecture/architecture-families` |
| LLaMA & Mistral architecture (what changed vs the original Transformer) | NB/06 § Llama Architecture, § "Mistral and MoE" header + images | `transformers/architecture/llama-mistral` |
| Mixture of Experts (top-k routing, load-balancing loss, capacity, sparse vs active params) | NB/06 § MoE (all); LT/01_PreTraining/lesson_04 (all); FT/5_Training_Objectives/Lesson_5_7 § MoE | `transformers/architecture/mixture-of-experts` |

### 2.4 pretraining

| Concept | Sources | Page |
|---|---|---|
| Causal language modeling (next-token objective, teacher forcing, sequence packing) | LT/01_PreTraining/lesson_01 (all); LT/01_PreTraining/lesson_07 (interview lab) | `pretraining/objectives/causal-language-modeling` |
| Exposure bias | ID/05_llm_transformer §E1; LT/01_PreTraining/lesson_01 §3 | `pretraining/objectives/exposure-bias` |
| Masked language modeling (+ NSP, RoBERTa/ELECTRA variants) | LT/01_PreTraining/lesson_02 | `pretraining/objectives/masked-language-modeling` |
| Span corruption (T5) | LT/01_PreTraining/lesson_03 §4 | `pretraining/objectives/span-corruption` |
| Long-context pretraining (data side, staged context growth) | LT/01_PreTraining/lesson_05 §1, §7; ID/02_data §B7 | `pretraining/scaling/long-context-training` |
| Scaling laws (Kaplan, Chinchilla, compute-optimal sizing) | LT/Chapter_03/lesson_07; FT/5_Training_Objectives/Lesson_5_7 § "Scale Law Basis" | `pretraining/scaling/scaling-laws` |
| ★ Training memory budget (weights + grads + Adam states + activations; "16 bytes/param") | FT/3_PEFT/Lesson_3_1 § "Memory Math of Full FT"; LT/Chapter_03/lesson_03 §1; FT/Supp_Floating_Point §7 | `pretraining/systems/training-memory-budget` |
| Distributed training (DP, TP, PP, how they combine) | LT/Chapter_03/lesson_03 §2–4, §6–7; ID/07_infra §G1 (distributed bugs) | `pretraining/systems/distributed-training` |
| ZeRO & FSDP | LT/Chapter_03/lesson_03 §5 | `pretraining/systems/zero-fsdp` |
| Gradient accumulation | LT/Chapter_03/lesson_04 §1–2, §5 | `pretraining/systems/gradient-accumulation` |
| Gradient checkpointing (activation recomputation) | LT/Chapter_03/lesson_04 §3–5 | `pretraining/systems/gradient-checkpointing` |
| Pretraining hyperparameters (full list, ranges by scale, β2 = 0.95) | LT/Chapter_04/lesson_01 §1–2, §5; LT/Chapter_04/lesson_02 (all); LT/Chapter_10/lesson_04 §1 | `pretraining/hyperparameters/pretraining-hyperparameters` |
| Hyperparameter search (grid, random, Bayesian, Hyperband/ASHA, PBT) | LT/Chapter_04/lesson_03; LT/Chapter_10/lesson_01; LT/Chapter_10/lesson_06 (interview lab) | `pretraining/hyperparameters/hyperparameter-search` |
| μP & hyperparameter transfer | LT/Chapter_04/lesson_04; LT/Chapter_10/lesson_02 §2 | `pretraining/hyperparameters/mu-p` |
| Hyperparameter tuning workflow (sweep order, shrinking the search space, coordinate-wise from a baseline, modality differences) | LT/Chapter_04/lesson_05, lesson_07 (lab); LT/Chapter_10/lesson_02 §3–6, lesson_03, lesson_04 §4–5, lesson_05 | `pretraining/hyperparameters/tuning-workflow` |
| Reading loss curves | LT/Chapter_03/lesson_08; LT/Chapter_08/lesson_06; FT/8_Model_Evaluation/Lesson_8_1 § "Healthy Learning Curve" | `pretraining/diagnostics/loss-curves` |
| Training instability & loss spikes (playbook) | LT/Chapter_03/lesson_09; ID/05_llm_transformer §E2; ID/08_debugging Scenario 2; LT/Chapter_03/lesson_10 (lab) | `pretraining/diagnostics/training-instability` |

### 2.5 fine-tuning

| Concept | Sources | Page |
|---|---|---|
| Full fine-tuning (when justified, cost math) | LT/Chapter_07/lesson_02 §1–2, §5; FT/3_PEFT/Lesson_3_1 § "Problem You Hit on Day One" | `fine-tuning/foundations/full-fine-tuning` |
| Catastrophic forgetting | FT/3_PEFT/Lesson_3_1 § "Second Problem"; LT/Chapter_07/lesson_02 §3–4; FT/8_Model_Evaluation/Lesson_8_5 §2; ID/04_regularization §D5; ID/08_debugging Scenario 4 | `fine-tuning/foundations/catastrophic-forgetting` |
| Fine-tuning decision framework (symptom → root cause → intervention; prompt vs RAG vs FT; routing among methods) | LT/Chapter_05/lesson_01, lesson_11, lesson_12 (lab); LT/Chapter_07/lesson_09, lesson_10 (lab) | `fine-tuning/foundations/fine-tuning-decision-framework` |
| Capability gap diagnosis (instruction vs knowledge vs formatting gaps; vocabulary vs distribution mismatch) | LT/Chapter_05/lesson_02, lesson_03 | `fine-tuning/foundations/capability-gap-diagnosis` |
| PEFT overview & method selection (why PEFT, landscape, decision matrix) | FT/3_PEFT/Lesson_3_1 § "Ideal Solution" → "Landscape"; FT/3_PEFT/Lesson_3_7 (all); LT/Chapter_07/lesson_06 §1, §5 | `fine-tuning/peft/peft-overview` |
| Adapter tuning | FT/3_PEFT/Lesson_3_2 (all); LT/Chapter_07/lesson_06 §3 | `fine-tuning/peft/adapter-tuning` |
| Prompt tuning | FT/3_PEFT/Lesson_3_3 § Prompt Tuning, § "Rarely Used", § GPT-3 example | `fine-tuning/peft/prompt-tuning` |
| Prefix tuning | FT/3_PEFT/Lesson_3_3 § Prefix Tuning, § differences; LT/Chapter_07/lesson_06 §2 | `fine-tuning/peft/prefix-tuning` |
| **LoRA** (math, init, α, targets, rank, merging, hyperparameters, code) | FT/3_PEFT/Lesson_3_4 (all); LT/Chapter_07/lesson_04 (all); LT/Chapter_08/lesson_01 (all) | `fine-tuning/peft/lora` |
| **QLoRA** (NF4 + double quant + paged optimizers, gradient problem, forward/backward walkthrough) | FT/3_PEFT/Lesson_3_5 (all); LT/Chapter_07/lesson_05 (all); RE/Quantization/Lesson_7 § "QLoRA", § "Why the base model has to stay frozen", § memory | `fine-tuning/peft/qlora` |
| DoRA | FT/3_PEFT/Lesson_3_6 § DoRA | `fine-tuning/peft/dora` |
| IA³ | FT/3_PEFT/Lesson_3_6 § IA³; LT/Chapter_07/lesson_06 §4 | `fine-tuning/peft/ia3` |
| LoftQ | FT/3_PEFT/Lesson_3_6 § LoftQ | `fine-tuning/peft/loftq` |
| ★ Multi-LoRA serving (S-LoRA, Punica, vLLM, LoRAX) | — (core missing); replaces the "adapters for multi-task serving" claim in FT/3_PEFT/Lesson_3_2, Lesson_3_7 | `inference/serving/multi-lora-serving` |
| Domain adaptation (continued pretraining/DAPT, tokenizer extension, CPT → SFT) | FT/5_Training_Objectives/Lesson_5_1; LT/Chapter_07/lesson_01 | `fine-tuning/objectives/domain-adaptation` |
| Instruction tuning (diversity, self-instruct, templates, loss masking, multi-turn masking, system prompt) | FT/5_Training_Objectives/Lesson_5_2; LT/Chapter_07/lesson_03; ID/05_llm_transformer §E6 | `fine-tuning/objectives/instruction-tuning` |
| SFT data preparation (cleaning, dedup, masked tokenization, splits, padding) | LT/Chapter_07/lesson_07 | `fine-tuning/objectives/sft-data-preparation` |
| Tool use & function calling (training data, multi-turn trajectories, diagnosis) | FT/5_Training_Objectives/Lesson_5_4; LT/Chapter_05/lesson_04 | `fine-tuning/objectives/tool-calling` |
| Code model training (code data, execution feedback, repo-level context) | FT/5_Training_Objectives/Lesson_5_5 (except FIM, pass@k); LT/Chapter_05/lesson_07 | `fine-tuning/objectives/code-models` |
| Fill-in-the-middle (FIM) | FT/Supplemental/Supp_Fill_In_The_Middle; FT/5_Training_Objectives/Lesson_5_5 § FIM | `fine-tuning/objectives/fill-in-the-middle` |
| Reasoning training (CoT distillation, thinking tokens, R1 recipe, diagnosis) | FT/5_Training_Objectives/Lesson_5_3 § CoT, § R1, § thinking tokens, § practical; LT/Chapter_05/lesson_05 | `fine-tuning/objectives/reasoning-training` |
| Structured output & constrained decoding | LT/Chapter_05/lesson_06 | `fine-tuning/objectives/structured-output` |
| Multilingual capability | LT/Chapter_05/lesson_08 | `fine-tuning/objectives/multilingual` |
| Safety & refusal calibration | LT/Chapter_05/lesson_10 | `fine-tuning/objectives/refusal-calibration` |
| Small language model training (data quality, synthetic data, Phi-3) | FT/5_Training_Objectives/Lesson_5_6 | `fine-tuning/objectives/slm-training` |
| LLM vs SLM (architecture, philosophy, where each wins) | FT/5_Training_Objectives/Lesson_5_7 (except MoE, scaling sections) | `fine-tuning/objectives/llm-vs-slm` |
| Knowledge distillation (soft labels, response/logit/feature distillation) | FT/Supplemental/Supp_Knowledge_Distillation; FT/5_Training_Objectives/Lesson_5_6 § Pillar 3; FT/9_Case_Studies/Case_Study_4 § Step 7 | `fine-tuning/objectives/knowledge-distillation` |
| Fine-tuning hyperparameters (LR vs pretraining, epochs, effective batch, small vs large tuning, defending choices) | LT/Chapter_08/lesson_02, lesson_03, lesson_04, lesson_07 (lab); LT/Chapter_10/lesson_04 §2 | `fine-tuning/hyperparameters/fine-tuning-hyperparameters` |
| Fine-tuning triage (underfit vs overfit vs data problem; failure-mode flowchart) | LT/Chapter_07/lesson_08; FT/8_Model_Evaluation/Lesson_8_5 §5, § flowchart | `fine-tuning/diagnostics/fine-tuning-triage` |

### 2.6 alignment

| Concept | Sources | Page |
|---|---|---|
| Why alignment (what SFT cannot guarantee, 3-stage pipeline) | FT/6_Alignment/Lesson_6_1; LT/Chapter_09/lesson_01 §1–2 | `alignment/foundations/why-alignment` |
| RL for LLMs (policy, state/action, return, policy gradient, advantage, on/off-policy) | FT/6_Alignment/Lesson_6_2 | `alignment/foundations/rl-for-llms` |
| Reward models (comparison pairs, Bradley–Terry loss, preference data collection, evaluation, TRL code) | FT/6_Alignment/Lesson_6_4; LT/Chapter_09/lesson_01 §3; LT/Chapter_09/lesson_04 §1 | `alignment/rewards/reward-models` |
| Reward hacking (Goodhart, over-optimization curve, mitigations, detection) | FT/6_Alignment/Lesson_6_5; LT/Chapter_09/lesson_04 §2–5; LT/Chapter_09/lesson_07 §2; FT/8_Model_Evaluation/Lesson_8_5 §3; ID/05_llm_transformer §E5 | `alignment/rewards/reward-hacking` |
| Process vs outcome reward models (PRM vs ORM, best-of-N) | FT/Supplemental/Supp_PRM_vs_ORM; FT/5_Training_Objectives/Lesson_5_3 § ORM vs PRM | `alignment/rewards/prm-vs-orm` |
| PPO for RLHF (four models, clipped objective, clip range, reward normalization) | FT/6_Alignment/Lesson_6_6; LT/Chapter_09/lesson_01 §4–5; LT/Chapter_09/lesson_06 §2–4 | `alignment/methods/ppo-rlhf` |
| DPO (derivation, β, limitations, TRL code) | FT/6_Alignment/Lesson_6_7; LT/Chapter_09/lesson_02 | `alignment/methods/dpo` |
| GRPO (group baseline, verifiable rewards, R1) | FT/6_Alignment/Lesson_6_8; LT/Chapter_09/lesson_03 §1–2; FT/5_Training_Objectives/Lesson_5_3 § GRPO | `alignment/methods/grpo` |
| RLOO & ReMax | LT/Chapter_09/lesson_03 §3–5 | `alignment/methods/rloo-remax` |
| ORPO | FT/6_Alignment/Lesson_6_9 | `alignment/methods/orpo` |
| SimPO | FT/6_Alignment/Lesson_6_10 § SimPO; LT/Chapter_10/lesson_03 §3 (tuning example) | `alignment/methods/simpo` |
| KTO | FT/6_Alignment/Lesson_6_10 § KTO | `alignment/methods/kto` |
| IPO | FT/6_Alignment/Lesson_6_10 § IPO | `alignment/methods/ipo` |
| Constitutional AI & RLAIF | LT/Chapter_09/lesson_05; FT/6_Alignment/Lesson_6_5 § "Mitigation 4" | `alignment/methods/constitutional-ai` |
| Choosing an alignment method (decision matrix) | FT/6_Alignment/Lesson_6_10 § comparison, § decision guide; FT/6_Alignment/Lesson_6_11; LT/Chapter_09/lesson_08 (lab); LT/Chapter_10/lesson_04 §3 | `alignment/practice/alignment-method-selection` |
| Mode collapse & alignment tax | LT/Chapter_09/lesson_07 §1, §3–5; FT/8_Model_Evaluation/Lesson_8_5 §4 | `alignment/practice/mode-collapse-alignment-tax` |

### 2.7 evaluation

| Concept | Sources | Page |
|---|---|---|
| Perplexity & held-out loss | FT/8_Model_Evaluation/Lesson_8_1; LT/Chapter_06/lesson_01 | `evaluation/training-metrics/perplexity` |
| BLEU, ROUGE & BERTScore | FT/8_Model_Evaluation/Additional.md | `evaluation/training-metrics/generation-metrics` |
| LLM benchmarks & contamination (MMLU, HellaSwag, GSM8K, TruthfulQA, HumanEval, MT-Bench, IFEval) | FT/8_Model_Evaluation/Lesson_8_2; LT/Chapter_06/lesson_02 | `evaluation/benchmarks/llm-benchmarks` |
| pass@k | FT/5_Training_Objectives/Lesson_5_5 § pass@k | `evaluation/benchmarks/pass-at-k` |
| BFCL (function-calling leaderboard) | FT/5_Training_Objectives/Lesson_5_4 § BFCL; FT/9_Case_Studies/Case_Study_3 § Step 5 | `evaluation/benchmarks/bfcl` (short) |
| LLM-as-judge & win rates (biases, calibration) | FT/8_Model_Evaluation/Lesson_8_3; LT/Chapter_06/lesson_04 | `evaluation/judging/llm-as-judge` |
| Alignment evaluation (reward, KL, win rate, regression, safety) | FT/8_Model_Evaluation/Lesson_8_4 | `evaluation/judging/alignment-evaluation` |
| Eval design & custom harness (capability-specific evals, needle-in-a-haystack, validation sets) | LT/Chapter_06/lesson_03, lesson_05, lesson_07 (lab); LT/Chapter_05/lesson_09; LT/Chapter_08/lesson_05 §2–4; ID/06_eval §F2 | `evaluation/design/eval-design` |
| Offline vs online mismatch ("eval says better, users say worse"; metric–task mismatch) | LT/Chapter_06/lesson_06; ID/06_eval §F1; ID/08_debugging Scenario 3 | `evaluation/design/offline-online-mismatch` |

### 2.8 inference

| Concept | Sources | Page |
|---|---|---|
| Inference bottleneck (memory-bandwidth bound, prefill vs decode, arithmetic intensity) | FT/11_Inference/Lesson_11_1; RE/kv_cache_reduce/Lesson_2_2 § "Prefill vs Decode"; NB/04_attention § Flash "Memory Bound vs Compute Bound" | `inference/bottlenecks/inference-bottleneck` |
| PagedAttention | FT/11_Inference/Lesson_11_2 § fragmentation, § PagedAttention; RE/kv_cache_reduce/Lesson_2_2 § "PagedAttention" | `inference/serving/paged-attention` |
| Continuous batching (scheduler policies, queuing view) | FT/11_Inference/Lesson_11_3 | `inference/serving/continuous-batching` |
| Speculative decoding (Medusa, EAGLE) | FT/11_Inference/Lesson_11_5 | `inference/serving/speculative-decoding` |
| Serving frameworks (vLLM, TGI, TensorRT-LLM, Ollama/llama.cpp) | FT/11_Inference/Lesson_11_7 | `inference/serving/serving-frameworks` |
| ★ Quantization basics (absmax, zero-point, per-tensor/channel/group/token, error, weight-only vs activation) | RE/Quantization/Lesson_3 (all); RE/Quantization/Lesson_2 § "Weights vs Activations"; FT/11_Inference/Lesson_11_4 § "Weight-Only vs Activation" | `inference/quantization/quantization-basics` |
| Post-training quantization & LLM.int8() (outliers, mixed-precision decomposition, static vs dynamic) | RE/Quantization/Lesson_4; FT/11_Inference/Lesson_11_4 § outliers, § LLM.int8(); RE/Quantization/llm_int8.png | `inference/quantization/llm-int8` |
| GPTQ | RE/Quantization/Lesson_5; FT/11_Inference/Lesson_11_4 § GPTQ | `inference/quantization/gptq` |
| AWQ | RE/Quantization/Lesson_6; FT/11_Inference/Lesson_11_4 § AWQ | `inference/quantization/awq` |
| **NF4** (NormalFloat 4-bit) | RE/Quantization/Lesson_7 § Recap → § "Quality of NF4 vs INT4"; FT/3_PEFT/Lesson_3_5 § NF4, § "Why NF4's Levels Can Be Computed Once" | `inference/quantization/nf4` |
| Double quantization | RE/Quantization/Lesson_7 § Double Quantization; FT/3_PEFT/Lesson_3_5 § Double Quantization; LT/Chapter_07/lesson_05 §3 | `inference/quantization/double-quantization` |
| GGUF / llama.cpp formats | FT/11_Inference/Lesson_11_4 § GGUF | `inference/quantization/gguf` (short) |
| Rotation for quantization (Hadamard, FWHT) | NB/04_attention § "Improving Quantization with Rotation" … § FWHT; RE/kv_cache_reduce/Lesson_3_3 § "Quantization Problem and Hadamard Rotation" | `inference/quantization/hadamard-rotation` |
| Quantization method comparison (quality vs speed vs memory) | FT/11_Inference/Lesson_11_4 § trade-off matrix; RE/Quantization/Lesson_7 § "Chapter Summary" | `inference/quantization/quantization-comparison` |
| Repetition & degenerate generation | ID/05_llm_transformer §E4; ID/08_debugging Scenario 5 | `inference/decoding/repetition-degeneration` |

### 2.9 multimodal

| Concept | Sources | Page |
|---|---|---|
| Image tokenization (ViT patches, dynamic tiling, pixel shuffle, token counts) | FT/7_Multimodal/Lesson_7_1 | `multimodal/vision/image-tokenization` |
| Vision–language connectors (MLP projector, Q-Former, Perceiver resampler) | FT/7_Multimodal/Lesson_7_2 | `multimodal/vision/vision-language-connectors` |
| Contrastive learning & CLIP (InfoNCE, zero-shot) | FT/Supplemental/Supp_Contrastive_Learning_CLIP; NB/05_bert_and_sbert § "Multiple Negative Ranking Loss (InfoNCE)" | `multimodal/vision/clip-contrastive-learning` |
| Multimodal generation (special tokens, VQ-VAE tokens, LLM + diffusion, output heads) | FT/7_Multimodal/Lesson_7_3 | `multimodal/vision/multimodal-generation` |
| Multimodal training stages (what is frozen when) | FT/7_Multimodal/Lesson_7_4; LT/Chapter_10/lesson_05 §3 | `multimodal/training/multimodal-training-stages` |
| Audio & video in LLMs | FT/7_Multimodal/Lesson_7_5 | `multimodal/audio-video/audio-video-llms` |

### 2.10 mlops (AWS)

| Concept | Sources | Page |
|---|---|---|
| AWS services for ML (SageMaker, EC2, S3, ECR, IAM, CloudWatch) | FT/10_AWS_Deployment/Lesson_10_1 | `mlops/aws/aws-ml-services` |
| Deploying to a SageMaker endpoint (TGI DLC, custom vLLM container) | FT/10_AWS_Deployment/Lesson_10_2 | `mlops/aws/sagemaker-deployment` |
| Endpoint types, instance choice & auto-scaling (incl. Inferentia2, multi-model endpoints) | FT/10_AWS_Deployment/Lesson_10_3 | `mlops/aws/endpoints-autoscaling` |
| Monitoring LLMs in production | FT/10_AWS_Deployment/Lesson_10_4 | `mlops/aws/llm-monitoring` |
| ML pipelines, model registry, CI/CD & blue-green | FT/10_AWS_Deployment/Lesson_10_5 | `mlops/aws/ml-pipelines-cicd` |

### 2.11 debugging

Most Issues_and_Debugging sections are already mapped above to the concept they describe (each has the same Intuition → Symptoms → Diagnosis → Experiment → Fix → Misdiagnosis shape, which becomes the page's **Break-it** item and gotchas). The remaining failure modes that are concepts in their own right:

| Concept | Sources | Page |
|---|---|---|
| Debugging methodology (symptom → root cause → intervention; one change at a time) | ID/index.md § "debugging philosophy"; LT/Chapter_05/lesson_01 §1, §4; ID/08_debugging § closing note | `debugging/methodology/debugging-methodology` |
| Label noise | ID/02_data §B1 | `debugging/data/label-noise` |
| Data leakage | ID/02_data §B3 | `debugging/data/data-leakage` |
| Distribution shift (covariate shift, insufficient diversity) | ID/02_data §B4–B5; ID/08_debugging Scenario 1 | `debugging/data/distribution-shift` |
| Reproducibility & non-determinism | ID/07_infra §G1; ID/08_debugging Scenario 8 | `debugging/infra/reproducibility` |
| Data-pipeline & checkpoint/resume bugs | ID/07_infra §G2–G3 | `debugging/infra/pipeline-checkpoint-bugs` |

The 8 capstone scenarios in `ID/08_debugging.md` are each assigned to the page named in the tables above (Scenario 1 → distribution-shift, 2 → training-instability, 3 → offline-online-mismatch, 4 → catastrophic-forgetting, 5 → repetition-degeneration, 6 → batch-size-scaling, 7 → attention-collapse, 8 → reproducibility). They also all appear in the Gotcha Log.

### 2.12 playbooks (end-to-end case studies)

| Page | Sources |
|---|---|
| `playbooks/case-studies/chat-model-pipeline` | FT/9_Case_Studies/Case_Study_1 |
| `playbooks/case-studies/medical-domain-pipeline` | FT/9_Case_Studies/Case_Study_2 |
| `playbooks/case-studies/tool-use-pipeline` | FT/9_Case_Studies/Case_Study_3 |
| `playbooks/case-studies/reasoning-model-pipeline` | FT/9_Case_Studies/Case_Study_4 |

These link out to concept pages for every method they use, so they stay short and do not repeat the concept explanations.

### 2.13 Interview labs (no separate pages)

The LT "Interview Lab" lessons are merged into the 🎤 Interview tab and the **Explain-it** script of the concept they are about:

| Lab | Goes into |
|---|---|
| LT/01_PreTraining/lesson_07 "Explain decoder model training" | causal-language-modeling |
| LT/Chapter_03/lesson_10 "How do you train the model" | training-instability + transformer (layered answer) |
| LT/Chapter_04/lesson_07, LT/Chapter_10/lesson_06 | tuning-workflow, hyperparameter-search |
| LT/Chapter_05/lesson_12 "Your mental model for fine-tuning" | fine-tuning-decision-framework |
| LT/Chapter_06/lesson_07 "How would you know your fine-tune worked" | eval-design |
| LT/Chapter_07/lesson_10 "Choosing a fine-tuning method" | peft-overview |
| LT/Chapter_08/lesson_07 "Defending hyperparameter choices" | fine-tuning-hyperparameters |
| LT/Chapter_09/lesson_08 "Choosing an alignment method" | alignment-method-selection |

---

## 3. Missing concepts

### Core (full pages): your notes depend on these but never explain them

| Concept | Why it is needed | Where your notes rely on it | Page |
|---|---|---|---|
| Straight-Through Estimator (STE) | Explains how gradients pass through rounding. Needed to see why QLoRA does *not* need STE but QAT does. | FT/3_PEFT/Lesson_3_5 § "Gradient Problem"; Fine_Tuning index (QAT) | `foundations/numerics/straight-through-estimator` |
| SVD & low-rank approximation | Behind "low intrinsic rank", LoftQ's init, MLA and Linformer compression. | FT/3_PEFT/Lesson_3_4, 3_6 § LoftQ; RE/kv_cache_reduce/Lesson_3_1; RE/linear_time_complexity/03_lesson | `foundations/math/svd-low-rank` |
| Training memory budget (incl. Adam optimizer states) | The "16 bytes per parameter" rule that drives every PEFT, ZeRO and QLoRA argument. Pieces are scattered over 3 files. | FT/3_PEFT/Lesson_3_1, 3_5; LT/Chapter_03/lesson_03 §1 | `pretraining/systems/training-memory-budget` |
| Multi-LoRA serving (S-LoRA, Punica, vLLM `--enable-lora`, LoRAX) | Current standard for serving many fine-tunes on one base model. Your notes recommend classic adapters for this, which is outdated. | FT/3_PEFT/Lesson_3_2, 3_4 § merging, 3_7 | `inference/serving/multi-lora-serving` |
| Chat templates (ChatML, Llama-3, special tokens, `apply_chat_template`) | Instruction tuning and loss masking depend on them. FT Part 2 Lesson 2.2 was planned but never written. | FT/5_Training_Objectives/Lesson_5_2 § Prompt Templates; LT/Chapter_07/lesson_03 §2 | `fine-tuning/objectives/chat-templates` |
| Decoding strategies (greedy, beam, temperature, top-k, top-p, repetition penalty) | Repetition fixes, GRPO sampling, speculative decoding acceptance, and pass@k all assume this. | ID/05_llm_transformer §E4; FT/6_Alignment/Lesson_6_8; FT/11_Inference/Lesson_11_5 | `inference/decoding/decoding-strategies` |
| Quantization basics | Exists as content (RE/Quantization/Lesson_3) but not as a shared prerequisite that QLoRA, GPTQ, AWQ and NF4 link to. Listed here because the PEFT notes assume it without linking. | FT/3_PEFT/Lesson_3_5 § "Quantization Problem" | `inference/quantization/quantization-basics` (built from your Lesson 3, plus added parts) |

### Peripheral (short stub pages: definition, why it matters, links)

| Concept | Mentioned in | Page |
|---|---|---|
| Paged optimizers | FT/3_PEFT/Lesson_3_5; RE/Quantization/Lesson_7 | `fine-tuning/peft/paged-optimizers` |
| LoRA variants (rsLoRA, LoRA+, PiSSA, VeRA, LoRA-GA) | not mentioned. Added because they change LoRA's recommended α and init. | `fine-tuning/peft/lora-variants` |
| Intrinsic dimension (Aghajanyan et al., 2020) | FT/3_PEFT/Lesson_3_4 § "Starting Insight" (implicitly) | `fine-tuning/peft/intrinsic-dimension` |
| Model merging (task arithmetic, TIES, DARE) | FT/3_PEFT/Lesson_3_4 § merging; FT/9_Case_Studies/Case_Study_1 § Step 6 | `fine-tuning/peft/model-merging` |
| Quantization-aware training (QAT) | FT/Index.md; llm_and_gen_ai.md | `inference/quantization/quantization-aware-training` |
| FP8 training and inference | RE/kv_cache_reduce/Lesson_3_2 § FA3 FP8; Lesson_2_2 § KV quantization | `foundations/numerics/fp8` |
| Importance sampling ratio | FT/6_Alignment/Lesson_6_6 § clipped objective | `alignment/foundations/importance-sampling` |
| Generalized advantage estimation (GAE) | FT/6_Alignment/Lesson_6_6 Phase 3 | `alignment/foundations/gae` |
| Prefix caching | FT/11_Inference/Lesson_11_7 (vLLM features) | `inference/serving/prefix-caching` |
| Retrieval-augmented generation (RAG) | LT/Chapter_05/lesson_11 (intervention menu); llm_and_gen_ai.md | `fine-tuning/foundations/rag-vs-fine-tuning` |
| Pretraining data pipeline (dedup, quality filters, mixing) | LT/Chapter_07/lesson_07 §2 ("reusing Chapter 1's discipline": Chapter 1 does not exist) | `pretraining/objectives/pretraining-data` |
| Activation functions; residual connections; backpropagation | see §2.1 | stubs in `foundations/building-blocks/` |

Roadmap-only topics in the two root checklists (CNNs, RNNs, RAG pipelines, agents, diffusion, pruning, Lion, and others) are **not** turned into pages. They will appear automatically on the **Missing Concepts** page (term, where mentioned, count) once the auto-linker runs. You can then promote any of them.

---

## 4. Known issues — located

| Issue | Where | Planned fix |
|---|---|---|
| LoRA init A=0, B=0 called a "symmetry problem" | FT/3_PEFT/Lesson_3_4 lines ~109–144 | ✎ Corrected: with both zero, ∂L/∂B = (∂L/∂ΔW)·Aᵀ = 0 and ∂L/∂A = Bᵀ·(∂L/∂ΔW) = 0, so neither ever moves (dead adapter). |
| A=0, B=random described as failing | same table | ✎ Corrected: ∂L/∂A = Bᵀ·∂L/∂ΔW ≠ 0, so A updates first and training proceeds. It is less stable, not a failure (Hu et al., 2021; PEFT docs). |
| "~20M" LoRA params | FT/3_PEFT/Lesson_3_5 line 111; Lesson_3_6 line 16 | Verified: r=16 on q,v for a 7B model = 8,388,608 ≈ 8.4M (Lesson 3.4's table is already right). The 20M is reworded as "e.g. r=16 on all 7 linear layers ≈ 40M" with the real numbers. |
| Multi-task serving → classic adapters | FT/3_PEFT/Lesson_3_2 lines 123, 155; Lesson_3_7 lines 28, 109, 175, 188 | ✎ Updated: multi-LoRA serving (S-LoRA 2023, Punica, vLLM, LoRAX) is now standard and usually preferred. |
| Llama-2-70B r=16 on q,k,v,o = 83.9M | **not found in the inbox** | ✦ Added as a worked example on the LoRA page: with GQA, k/v_proj are 8192→1024, so it is 65.5M; 83.9M assumes full MHA. |

Other likely corrections I noticed while mapping, to verify in Step 2: QLoRA memory table figures (FT/3_PEFT/Lesson_3_5 line 313), FlashAttention speedup numbers (FT/11_Inference/Lesson_11_6), "FlashAttention-3" coverage that stops at FA-2 in NB/04_attention, AWS instance names and prices, the GQA head counts in the KV-cache examples, and serving-framework feature claims (these change quickly).

---

## 5. Prerequisite links (key chains)

```
floating-point-formats → mixed-precision-training → training-memory-budget
adam → training-memory-budget → full-fine-tuning → peft-overview
svd-low-rank → intrinsic-dimension → lora → qlora / dora / loftq / lora-variants → multi-lora-serving
quantization-basics → nf4 → double-quantization → qlora
quantization-basics → straight-through-estimator → quantization-aware-training
quantization-basics → llm-int8 → gptq → awq → quantization-comparison
softmax → scaled-dot-product-attention → attention-masking → multi-head-attention → cross-attention → transformer
multi-head-attention → kv-cache → mqa-gqa → multi-head-latent-attention
kv-cache → paged-attention → continuous-batching → multi-lora-serving
positional-encoding → sinusoidal → learned → relative-position-bias → alibi → rope → rope-extensions
cross-entropy → causal-language-modeling → instruction-tuning → chat-templates
kl-divergence + rl-for-llms → reward-models → ppo-rlhf → dpo → orpo / simpo / ipo / kto ; ppo-rlhf → grpo → rloo-remax
perplexity → llm-benchmarks → llm-as-judge → eval-design
```

Each page's frontmatter `prerequisites` and `related` are generated from this map.

---

## 6. Totals

- **~150 concept pages from your notes**, **7 core missing-concept pages**, **~12 peripheral stubs**, **4 playbooks**: about **173 pages**.
- 3 existing demo pages (attention-mechanism, softmax, transformers) are merged into the new hierarchy, and the old URLs redirect.
- 20 empty files and ~10 index/meta files produce no pages but are archived.

## 7. Decisions I need from you

1. **Scope and order.** Every page gets the full treatment (angle tabs, interactive visualisation, 5 practice modes, sources), so ~173 pages is several long sessions of work. My recommendation:
   - **Wave 1 (this run):** all site infrastructure (registry, auto-linker, previews, Missing Concepts, /revise, Gotcha Log, graph, export/import, `/process-inbox`) plus the **PEFT + quantization cluster** at full quality, including its prerequisites. That is ~25 pages: floating-point, mixed precision, adam, training-memory-budget, svd, STE, quantization-basics, nf4, double-quant, llm-int8, gptq, awq, full-FT, catastrophic-forgetting, peft-overview, adapters, prompt, prefix, LoRA, QLoRA, DoRA, IA³, LoftQ, multi-LoRA serving, paged optimizers, plus the 3 merged attention pages so the mixed /revise session spans ≥3 areas. All your "Done = verified" checks apply to this wave.
   - **Later waves:** the remaining areas in learning order, run through the same pipeline. Only files whose content is fully merged move to `archive/`; everything else stays in `inbox/`.
   - The alternative is all ~173 pages in one pass, which means thinner interactive work per page.
2. **Existing demo pages:** move them into `transformers/attention/…` and `foundations/building-blocks/softmax` with redirects from the old URLs? (Recommended: yes.)
3. **Debugging chapter:** distribute each failure mode into the concept page it belongs to (as Break-it and gotchas) and keep standalone pages only for the 6 in §2.11. (Recommended.) The alternative is one page per failure mode (~40 pages).
4. **Granularity:** a few places could be split or merged differently. Each has a recommended default; tell me if you want another:
   - KL divergence is one page, used by both losses and alignment. Not split.
   - MQA and GQA are one page.
   - Prompt tuning and prefix tuning are two pages.
   - Each optimizer gets its own page.
   - LoRA hyperparameters live inside the LoRA page.

Note on tooling: the **webapp-testing** and **ml-notes-site** skills are not installed in this environment. I will test with Playwright directly (it is already a dev dependency) and create the `ml-notes-site` skill myself in Step 6. **frontend-design** is available, and I will use it for the UI work.
