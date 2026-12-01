# LLM Model Inference & Hosting — Complete Learning Roadmap

> **Role of Teacher**: Every task includes *why* we do it, *what alternatives exist*, and *trade-offs* so
> you are prepared for both real-world engineering and interviews.
> Tasks progress from simple → hard. Read theory first, then do the practical.

---

## 📦 PHASE 0 — Prerequisites & Mental Model
*Before touching any GPU, build the right mental model.*

- [ ] **Task 0.1** — Understand the LLM inference pipeline (token-by-token generation, prefill vs decode phase, TTFT vs TPS metrics)
- [ ] **Task 0.2** — Understand GPU memory layout: model weights, KV cache, activations — and why VRAM is the bottleneck
- [ ] **Task 0.3** — Learn the difference between *training* vs *inference* compute patterns (why inference needs different optimizations)

---

## 🧪 PHASE 1 — Baseline: Naïve HuggingFace Inference
*Start from scratch so you feel the pain points that motivate every optimization.*

- [ ] **Task 1.1** — Run naïve HuggingFace `pipeline()` inference on a small model (e.g. `TinyLlama-1.1B`) and measure:
  - Tokens per second (TPS)
  - Time To First Token (TTFT)
  - Peak GPU memory (VRAM)
- [ ] **Task 1.2** — Run the same with `model.generate()` manually so you understand the generation loop
- [ ] **Task 1.3** — Simulate 5 concurrent users with naïve HuggingFace and observe what breaks (no batching → OOM or queue stall)

> **Why**: This baseline shows you *why* inference servers exist. Without it, vLLM feels like magic with no motivation.

---

## 🧠 PHASE 2 — KV Cache & Memory — The Core Problem
*The single most important concept in LLM serving.*

- [ ] **Task 2.1** — Visualize the KV cache: what is it, why does it grow with sequence length, why does it cause memory fragmentation
- [ ] **Task 2.2** — Understand static vs dynamic batching and why naive batch = wasted VRAM
- [ ] **Task 2.3** — Understand PagedAttention (vLLM's core innovation): OS-style virtual memory paging applied to KV cache
- [ ] **Task 2.4** — Compare: HuggingFace (eager), FlashAttention-2, PagedAttention — what each solves and at what cost

> **Interview Question**: "What is KV cache and why does it fragment GPU memory?" — You should be able to draw this.

---

## ⚡ PHASE 3 — vLLM: The Inference Engine
*Learn the most popular production inference engine.*

- [ ] **Task 3.1** — Install vLLM and run offline batch inference — compare TPS to Phase 1 baseline
- [ ] **Task 3.2** — Launch vLLM as an OpenAI-compatible API server (`vllm serve`)
- [ ] **Task 3.3** — Stress-test with concurrent users using `locust` or `asyncio` — measure throughput & latency percentiles (p50, p95, p99)
- [ ] **Task 3.4** — Tune vLLM parameters for production:
  - `--max-model-len`, `--gpu-memory-utilization`, `--tensor-parallel-size`
  - Understand what each knob does and what breaks if you get it wrong
- [ ] **Task 3.5** — Build a live Gradio monitoring dashboard (Capstone for vLLM phase)

---

## 🚀 PHASE 4 — Inference Optimizations (Beyond PagedAttention)
*Know the full optimization toolkit — critical for senior roles.*

- [ ] **Task 4.1** — **Quantization** (reduce model size & memory):
  - INT8 (bitsandbytes), INT4 (GPTQ, AWQ), GGUF/llama.cpp
  - Trade-off: accuracy drop vs speed/memory gain
  - Practical: load same model in FP16 vs INT4 and compare quality + speed
- [ ] **Task 4.2** — **Speculative Decoding** (speed up without quality loss):
  - How it works: small "draft" model proposes tokens, large model verifies in parallel
  - When to use it: latency-sensitive single-user scenarios vs throughput-heavy multi-user
  - Practical: enable speculative decoding in vLLM and measure TTFT improvement
- [ ] **Task 4.3** — **Continuous Batching** (vs static batching):
  - Why it increases GPU utilization dramatically
  - How vLLM implements it internally
- [ ] **Task 4.4** — **Tensor Parallelism & Pipeline Parallelism**:
  - When a model doesn't fit on one GPU
  - Trade-off: communication overhead vs memory distribution
  - Practical: simulate with `tensor_parallel_size=2` if you have 2 GPUs (or use a free cloud)
- [ ] **Task 4.5** — **FlashAttention-2 & FlashAttention-3**:
  - IO-aware attention — why it's faster than standard attention
  - Which engines use it by default
- [ ] **Task 4.6** — **Prefix Caching / Prompt Caching**:
  - Cache the KV of repeated system prompts
  - Huge win for chatbots with long system prompts
  - Practical: measure TTFT with/without prefix cache enabled in vLLM
- [ ] **Task 4.7** — **Batched Prefill (Chunked Prefill)**:
  - Why long prompts hurt decode latency
  - How chunked prefill fixes it

> **Interview Cheat Sheet**: Be able to explain each optimization in 2 sentences, its trade-off, and when NOT to use it.

---

## 📍 PHASE 5 — Model Sources & Loading Pipeline
*Where do models come from and how do they reach memory?*

- [ ] **Task 5.1** — **Model Registries — Where Models Live**:
  | Source | Use Case | Cost |
  |---|---|---|
  | HuggingFace Hub | Open source community models | Free |
  | AWS SageMaker Model Registry | Enterprise MLOps pipeline | Paid |
  | AWS S3 | Store custom fine-tuned models | Paid (cheap) |
  | GCS / Azure Blob | Same as S3 for other clouds | Paid |
  | Local disk / NFS | On-prem or local dev | Free |
  | NVIDIA NGC Registry | Optimized NVIDIA model containers | Free/Paid |

- [ ] **Task 5.2** — **Full Fetch → Load → Inference Pipeline**:
  1. Download weights (`huggingface_hub.snapshot_download` or `aws s3 cp`)
  2. Load into CPU RAM → transfer to GPU VRAM
  3. Warm up (dummy forward pass to JIT compile kernels)
  4. Start serving (accept requests)
  - Practical: time each step separately and understand which is the bottleneck
- [ ] **Task 5.3** — **Lazy Loading vs Eager Loading**:
  - `device_map="auto"` vs explicit placement
  - `low_cpu_mem_usage=True` and why it matters for large models
- [ ] **Task 5.4** — **Model Sharding for Large Models**:
  - What happens when a 70B model won't fit even on disk loading?
  - Accelerate's `init_empty_weights` + `load_checkpoint_and_dispatch`

---

## 🖥️ PHASE 6 — Local Hosting
*Run models on your own machine — zero cloud cost.*

- [ ] **Task 6.1** — **Ollama** (simplest local server):
  - `ollama run llama3` — 1-command inference
  - When to use: local dev, no GPU required (CPU fallback)
  - Trade-off: less configurable than vLLM
- [ ] **Task 6.2** — **llama.cpp** (CPU + GPU hybrid):
  - GGUF format, quantized models
  - Perfect for laptops without dedicated GPU
  - Trade-off: slower than GPU-only but runs anywhere
- [ ] **Task 6.3** — **vLLM on local GPU**:
  - Any NVIDIA GPU ≥ 8GB VRAM
  - Practical: serve TinyLlama or Phi-3 locally with vLLM
- [ ] **Task 6.4** — **LM Studio** (GUI alternative):
  - No-code local model hosting
  - Good for non-engineers or quick demos

> **Decision Guide**: Ollama = quick dev. llama.cpp = no GPU. vLLM local = serious local perf testing.

---

## ☁️ PHASE 7 — Cloud Hosting (Free Tier Focus)
*Learn cloud deployment without spending money.*

### Free GPU Providers (No Credit Card / Free Tier)
- [ ] **Task 7.1** — **Google Colab Free / Colab Pro** (T4 GPU):
  - Run vLLM in a notebook
  - Limitation: sessions die after idle, no persistent endpoint
- [ ] **Task 7.2** — **Kaggle Notebooks** (T4, 30h/week free):
  - Persistent for 12h, better than Colab for long runs
- [ ] **Task 7.3** — **Hugging Face Inference Endpoints (Free tier)**:
  - Deploy a model with 1 click, get a REST endpoint
  - Free tier has cold start and rate limits
- [ ] **Task 7.4** — **Modal.com** (free $30 credit, serverless GPU):
  - Serverless GPU — pay per second, great for learners
  - Practical: deploy vLLM on Modal with a Python decorator
- [ ] **Task 7.5** — **Replicate.com** (free credits):
  - Deploy and call models via API
  - Good for understanding managed inference

### AWS (Paid but learn the concepts)
- [ ] **Task 7.6** — **AWS SageMaker Real-Time Endpoint**:
  - How to deploy a HuggingFace model to SageMaker
  - Understand: endpoint config, model artifacts in S3, container images
  - Cost-saving tip: use `ml.g4dn.xlarge` spot instances
- [ ] **Task 7.7** — **AWS EC2 + vLLM** (DIY approach):
  - Launch a `g4dn.xlarge` (T4 GPU), SSH in, run vLLM
  - Understand: security groups, IAM roles, EBS storage
  - Trade-off: full control but you manage everything
- [ ] **Task 7.8** — **AWS Bedrock** (fully managed):
  - Call foundation models (Claude, Llama, Mistral) via API
  - No hosting needed — understand when to use vs self-host

> **Cost Tip**: For learning, use Modal or Colab first. Move to AWS only when testing cloud-specific deployment skills.

---

## 🔵🟢 PHASE 8 — Deployment Strategies
*How you release a new model version matters as much as the model itself.*

- [ ] **Task 8.1** — **Big Bang Deployment**:
  - Take everything down, deploy new version, bring everything up
  - Simple but risky: downtime + no rollback if it breaks
  - **Can you test locally?** Yes — just stop and restart your vLLM server
  - **Risk**: If new model has a bug, all users are affected immediately

- [ ] **Task 8.2** — **Rolling Deployment**:
  - Replace old instances one by one with new version
  - No downtime, gradual rollout
  - **Can you test locally?** Yes — simulate with 2 Docker containers behind nginx
  - **Risk**: Both versions run simultaneously — ensure API compatibility

- [ ] **Task 8.3** — **Blue-Green Deployment**:
  - Two identical environments: Blue (current) + Green (new)
  - Switch traffic from Blue → Green all at once via load balancer
  - Instant rollback: just point traffic back to Blue
  - **Can you test locally?** Yes — `docker-compose` with 2 vLLM containers + nginx
  - **Cost on Cloud**: Doubles your infrastructure cost temporarily
  - **Free test**: Use Docker on local machine — zero cost

- [ ] **Task 8.4** — **Canary Deployment**:
  - Send 5-10% of traffic to new version, monitor metrics, gradually increase
  - Safest strategy for ML models (detects quality regressions early)
  - **Can you test locally?** Yes — nginx `upstream` with `weight` directive
  - **Free cloud test**: Use AWS ALB weighted target groups or Istio on k8s
  - **ML-specific**: A/B test model quality (BLEU, user ratings) not just latency

- [ ] **Task 8.5** — **Shadow Deployment** (Bonus):
  - New model gets real traffic but responses are discarded
  - Compare outputs of old vs new model without user impact
  - Perfect for LLM quality validation before going live

- [ ] **Task 8.6** — **Practical: Simulate All Strategies Locally with Docker**:
  - Use Docker + nginx as a load balancer
  - Simulate rolling, blue-green, canary with 2 vLLM containers
  - Zero cost — runs on any laptop

> **Interview Question**: "How would you deploy a new LLM version with zero downtime and ability to roll back in 30 seconds?" → Answer: Blue-Green.
> "How would you validate a new model serves real users safely?" → Answer: Canary + Shadow.

---

## 🔧 PHASE 9 — Alternative Inference Engines
*vLLM is not the only choice — know the landscape.*

| Engine | Best For | Trade-off |
|---|---|---|
| **vLLM** | High throughput, multi-user serving | Heavy, complex setup |
| **TGI (Text Generation Inference)** | HuggingFace ecosystem, Docker-first | Slightly less throughput than vLLM |
| **TensorRT-LLM** | Maximum NVIDIA GPU performance | NVIDIA-only, complex build |
| **llama.cpp** | CPU/low-VRAM, quantized models | Slower, limited parallelism |
| **Ollama** | Local dev, ease of use | Not for production scale |
| **DeepSpeed-MII** | Microsoft ecosystem | Less community support |
| **OpenLLM (BentoML)** | Python-native packaging | Less battle-tested |

- [ ] **Task 9.1** — Run TGI (Text Generation Inference) and compare TPS with vLLM on same model
- [ ] **Task 9.2** — Understand when to choose TensorRT-LLM (production NVIDIA infra) vs vLLM (flexibility)

---

## 📊 PHASE 10 — Observability & Production Readiness
*You can't improve what you don't measure.*

- [ ] **Task 10.1** — Instrument with **Prometheus + Grafana**:
  - vLLM exposes `/metrics` endpoint natively
  - Track: TPS, TTFT, queue depth, GPU utilization, cache hit rate
- [ ] **Task 10.2** — **Request tracing** with OpenTelemetry
- [ ] **Task 10.3** — **Gradio Monitoring Dashboard** (Capstone):
  - Live charts of all metrics
  - Connect to vLLM metrics endpoint
- [ ] **Task 10.4** — **Auto-scaling**: understand when to scale up/down replicas based on queue depth

---

## 🎓 PHASE 11 — Capstone Projects

- [ ] **Capstone A** — Full local pipeline: Fetch model from HF Hub → Load with vLLM → Serve API → Monitor with Grafana
- [ ] **Capstone B** — Deploy to Modal (free cloud GPU) with canary deployment simulation
- [ ] **Capstone C** — Compare 3 deployment strategies (Big Bang, Rolling, Blue-Green) locally with Docker + nginx
- [ ] **Capstone D** — Benchmark: FP16 vs INT4 quantization — quality (perplexity) vs speed vs VRAM trade-off report

---

## 📚 Concept Reference (For Interviews)

| Concept | One-line answer |
|---|---|
| KV Cache | Stores past attention keys/values to avoid recomputation |
| PagedAttention | Non-contiguous GPU memory pages for KV cache — eliminates fragmentation |
| Continuous Batching | Dynamically add/remove requests mid-batch — maximizes GPU utilization |
| Speculative Decoding | Draft model guesses tokens, large model verifies — reduces latency |
| Tensor Parallelism | Split model weights across GPUs horizontally |
| Pipeline Parallelism | Split model layers across GPUs vertically |
| Quantization | Reduce weight precision (FP32→INT4) to save memory at cost of accuracy |
| Prefix Caching | Cache KV of repeated system prompts |
| Blue-Green Deploy | Two identical envs, instant traffic switch, instant rollback |
| Canary Deploy | Gradual traffic shift, safe ML model rollout |
| TTFT | Time To First Token — latency felt by user |
| TPS / Throughput | Tokens per second across all users |

---

*Last Updated: 2026-06-16*
*Start from Phase 0 and do not skip tasks — each builds on the previous.*
