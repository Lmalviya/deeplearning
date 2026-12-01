# AI Engineering Interview Prep — Nablon AI

## 0. What Nablon AI actually does (and why it matters for your prep)

Based on their public site, OpenAI partner page, and Crunchbase profile, Nablon AI is an **enterprise agentic AI company** (OpenAI Select Partner) that runs Fortune 500 workflows — supply chain, procurement, manufacturing, finance, compliance, healthcare ops — as autonomous multi-stage agent systems deployed **inside the customer's firewall**. Their stated stack combines:

- **Ontology + orchestration** — structured domain models feeding multi-agent workflows
- **Decision traces & auditability** — every agent decision must be explainable and logged (compliance-heavy verticals)
- **Evals & verification frameworks** — not vibes-based, systematic eval harnesses gating production changes
- **Reinforcement learning environments** — continuous feedback loops improving agent policy over time
- **A locally-deployed, GRPO-trained LLM engine** — for customers who need data sovereignty (no external data transfer)
- **Human-in-the-loop oversight** — agents act, humans guide, outcomes are measured

**What this predicts about the interview:** this is NOT going to be a leetcode-ML-theory interview. Expect heavy weighting toward:

1. **Agentic system design** (multi-agent orchestration, tool-use safety, decision traces, human oversight) — highest weight
2. **Production engineering / reliability** (observability, non-determinism, error containment, security) — high weight
3. **Enterprise RAG on messy data** (financial tables, dense PDFs, compliance docs, access control) — high weight
4. **Evaluation & RL** (eval harnesses, reward design, RLVR/GRPO conceptually — you don't need to derive the math, but you should be fluent in why GRPO exists and what it buys over PPO/RLHF) — medium-high weight
5. **Backend/systems fundamentals** (Python async, FastAPI, APIs, DBs) — medium weight, likely a filter round rather than the main event
6. **Classic ML/DL theory** (backprop, CNNs, bias-variance) — low weight, but don't be blindsided by one or two grounding questions
7. **Behavioral / judgment** — "tell me about a production failure," "trade-off between speed and reliability," domain communication skills — medium-high weight since they explicitly value people who can defend design choices to enterprise stakeholders

Use this doc as a full map. It's organized so you can go broad first (skim every section, note what's shaky) then go deep (spend real time on the sections marked ⭐ which are most likely to appear given Nablon's business).

---

## 1. How to use this guide

- Each section = one axis of the interview. Within each, questions go roughly **easy → hard**, and the hardest ones include a "framework" for how to structure your answer, not just a fact dump.
- For the ⭐ sections, actually rehearse out loud. Interviewers in this space grade on whether you sound like someone who has *operated* these systems, not read about them.
- At the end there's a **1-week and 3-day study plan**, and a set of **questions to ask them** that signal you understand their business.

---

## 2. ⭐ Agentic System Design

### 2.1 Fundamentals — be crisp on these definitions
- What distinguishes an "agent" from a chained LLM pipeline or a single function-calling call?
- Explain the ReAct loop (Reason → Act → Observe). What breaks when a step in that loop is wrong?
- Compare architectures: single-agent-with-tools vs. planner/executor split vs. multi-agent (supervisor/worker) vs. graph-based state machines (LangGraph-style).
- When would you deliberately NOT build an open-ended autonomous agent, and instead constrain it into a fixed workflow with a few tool calls? (Correct instinct: most "agentic" production systems today are actually constrained workflows — open-ended agents are rare and hard to make reliable; interviewers want you to know this.)
- What is "excessive agency" and why is it treated as a first-class risk category (see OWASP LLM Top 10 / agentic security frameworks)?

### 2.2 Multi-agent orchestration — design questions
- **Design a multi-agent loop where agents pass tasks or invoke tools safely.** Framework for your answer:
  1. Define roles explicitly (planner, retriever, executor, verifier/critic) — avoid "one blob agent that does everything."
  2. Define the **hand-off contract**: structured JSON/schema between agents, not free text, so a downstream agent can't be manipulated by an upstream agent's raw reasoning trace.
  3. Define **tool boundaries**: which tools are read-only vs. write/destructive; require explicit allow-lists per agent role (least privilege).
  4. Define **checkpoints**: after each hand-off, validate output against a schema (Pydantic) before it's consumed downstream — fail closed, not open.
  5. Define **termination conditions**: max iterations, max tool calls, a budget (tokens/time/cost), and a "give up and escalate to human" path.
  6. Add a **supervisor/critic agent** that reviews the trajectory, not just the final answer — this is what "decision traces" buys you.
- Supervisor-worker vs. peer-to-peer multi-agent topologies — trade-offs (supervisor = easier to control/audit but a bottleneck; peer-to-peer = more parallel but harder to keep coherent and auditable — worse fit for compliance-heavy enterprise use cases like Nablon's).
- How do you decide when a task needs multiple specialized agents vs. one agent with more tools?
- How do you prevent two agents from talking past each other (misaligned shared state)? — shared typed state object / blackboard pattern, versioned state, idempotent updates.
- How would you design agent-to-agent communication so it's replayable for audit (a literal requirement in Nablon's compliance/healthcare verticals)?

### 2.3 Error containment — the #1 practical topic
- **How do you prevent infinite loops or cascading errors when an agent misinterprets a tool output?** Structure your answer around layers of defense:
  1. **Hard limits**: max steps, max tool calls, wall-clock timeout, token/cost budget per task — enforced by the orchestrator, not the agent's own judgment.
  2. **Loop detection**: hash recent (action, observation) pairs; if the same action repeats N times with no state change, break and escalate.
  3. **Output validation at every tool boundary**: schema-validate tool results before feeding back into context; if a tool returns malformed/empty data, treat that as an error state, not as "the agent should figure it out."
  4. **Confidence/uncertainty signals**: if the agent's own self-reported confidence or a verifier model's score drops below a threshold, pause and escalate instead of continuing to act.
  5. **Circuit breakers on external systems**: if a downstream API is erroring, stop calling it after N failures rather than let the agent retry indefinitely.
  6. **Blast-radius limiting**: destructive/irreversible tool calls require either human approval or run against a staging/shadow environment first.
  7. **Rollback/idempotency**: design tools to be idempotent so a retried or duplicated action doesn't compound damage.
- What's the difference between a bug in your orchestration code and a "misinterpretation" failure mode unique to LLM agents? (The latter is a distribution/reasoning failure — you can't just unit-test your way out of it; you need evals + guardrails + human review.)
- How do you distinguish "agent stuck in unproductive loop" from "agent making legitimate incremental progress on a hard multi-step task"? (progress metrics: is state changing / are new facts being retrieved / is distance-to-goal decreasing according to a rubric)
- Cascading failure scenario: Agent A hallucinates a tool output → Agent B trusts it → Agent C takes a destructive action. How do you architect against this? (Answer: never let full raw context cascade unchecked — verify claims at each hop; treat inter-agent messages as **untrusted input** just like user input, not as ground truth.)

### 2.4 Tool design & safety
- What makes a good tool interface for an LLM to call reliably? (small number of tools per agent, unambiguous names/descriptions, strict typed schemas, deterministic and side-effect-documented behavior, clear error messages the model can act on)
- How do you handle partial failure / non-atomic multi-step tool operations? (idempotency keys, sagas/compensating actions, transactional outbox pattern)
- How do you version tools without breaking agents that were prompted/fine-tuned against an older tool schema?
- RAG-MCP / tool retrieval: with 100+ tools, how do you avoid overwhelming the agent's context and degrading tool-selection accuracy? (retrieve only the top-k relevant tool descriptions per step instead of dumping the full tool catalog into every prompt — this is a documented failure mode with small models especially)
- How do you rate-limit or budget tool calls per agent per task to control cost?

### 2.5 Memory (short-term vs long-term) — very likely to come up
- Define working memory (current context window) vs. short-term/session memory vs. long-term memory (persistent across sessions) vs. episodic memory (past experiences with outcomes) vs. procedural memory (learned skills/routines).
- **How do you manage long-term and short-term memory in autonomous agent systems?** Structure:
  1. Short-term: rolling window of last N turns + a periodically-updated running summary (avoids "lost in the middle" and keeps token budget under control).
  2. Long-term: externalize to a vector store (semantic memory — facts/preferences) + potentially a structured DB/knowledge graph for anything relational (better precision than vectors for facts with hard constraints, e.g., "user's manager is X").
  3. Retrieval policy: at the start of each turn/step, run a targeted semantic query against long-term store, inject only top-k relevant memories — don't dump the whole memory store into context.
  4. Write policy: not everything should be persisted — decide what's "memory-worthy" (explicit user statement, a completed decision, a correction) vs. ephemeral chatter. Have a lightweight "memory extraction" step, possibly its own small LLM call, that decides what to write.
  5. Consolidation/decay: summarize/merge old memories over time (like sleep consolidation) so the store doesn't grow unbounded and stale entries don't dominate retrieval.
  6. Conflict resolution: what happens when a new memory contradicts an old one? (recency-weighted, or explicit versioning with an audit trail — the audit trail matters a lot for Nablon's compliance use cases).
- How would you evaluate whether your memory system is actually helping vs. adding noise/latency? (A/B the agent with memory on/off on a benchmark of tasks requiring cross-session continuity; measure task success rate, not just "it retrieved something.")
- Context window pressure: sliding window vs. summarization vs. hierarchical summarization vs. hard token-budget allocation across (system prompt, tool defs, retrieved memory, conversation history) — know all four and their trade-offs.

### 2.6 Human-in-the-loop & escalation design (core to Nablon's pitch)
- How do you design an approval gate that doesn't become a bottleneck that defeats the purpose of automation? (risk-tiered approval — auto-approve low-risk/reversible actions, require sign-off only on high-risk/irreversible/high-value ones; batch approvals; asynchronous approval queues)
- How do you build "decision traces" that a non-technical compliance officer can audit? (structured, human-readable rationale logged at each decision point — not just raw chain-of-thought, which can be unfaithful to the actual decision process; log the evidence used, the rule/policy applied, and the alternative options considered)
- What do you do when the agent is uncertain? Passive failure (silently wrong) vs. active escalation — how do you calibrate the threshold?

### 2.7 Orchestration frameworks (know the landscape, don't over-index on one)
- LangGraph (graph-based, stateful, conditional edges, persistent checkpointing, human-in-the-loop interrupts) vs. CrewAI (role-based multi-agent) vs. AutoGen (conversation-driven, code-executing) vs. rolling your own state machine.
- Trade-offs of using a heavy framework vs. hand-rolled orchestration for a production, auditable, enterprise system — many senior interviewers actually want to hear "I'd rather hand-roll a simple explicit state machine for a compliance-critical workflow than depend on a framework's implicit control flow, because auditability and predictability matter more than developer velocity here." This aligns extremely well with Nablon's stated "decision traces" philosophy — say this if you believe it.

---

## 3. ⭐ RAG & Enterprise Data

### 3.1 Core pipeline — be able to whiteboard this cold
Ingest → parse/OCR → clean/normalize → chunk → (optionally contextualize each chunk) → embed → store/index → retrieve (dense/sparse/hybrid) → rerank → assemble prompt/context → generate → cite → evaluate/log.

### 3.2 Chunking
- Fixed-size vs. recursive character splitting (hierarchy of separators) vs. semantic chunking (group by embedding similarity) vs. structure-aware chunking (respect document headings/sections).
- What chunk size do you pick and why? (256–512 tokens for factual Q&A; 512–1024 for analytical/summarization; always validate empirically on your own eval set rather than trust a rule of thumb.)
- Parent-child chunking: retrieve on small chunks (precision) but expand to parent/full-section context before generation (recall + coherence).
- **How do you handle complex enterprise data structures (multi-page financial tables, dense PDFs) during chunking?**
  - Never naively character-split across a table — you'll sever rows from headers. Detect table regions first (layout-aware parsing / vision-based PDF parsing, or tools like unstructured.io, LlamaParse, or a VLM pass) and chunk tables as atomic units, or convert them to a structured format (Markdown table / JSON / CSV) before embedding, preserving row-header/column-header relationships explicitly in the chunk text.
  - Multi-page tables: track continuation across page breaks (re-attach headers to continuation rows) and keep a stable table ID/reference so the model can be told "this chunk is table X, page 4 of 7."
  - Dense PDFs with mixed layout (multi-column, footnotes, embedded charts): use layout-aware OCR/parsing (e.g., PDF layout models, not naive text extraction) to preserve reading order; extract images/charts separately and consider a VLM caption step for chart understanding.
  - Add rich metadata to every chunk (document type, section, page, table vs. prose, effective date, source system, access-control tags) — this metadata is what enables filtering, citation, and access control at query time.
  - Numbers/financial data specifically: consider a hybrid approach — keep the raw structured table in a separate queryable store (SQL) and let the agent decide when to query it directly ("text-to-SQL" style) instead of forcing every numeric fact through embedding-based retrieval, which is lossy for precise figures.

### 3.3 Embeddings & retrieval
- Dense (embedding-based semantic) vs. sparse (BM25/keyword) vs. hybrid retrieval — when does each win? (sparse wins on exact terms — part numbers, legal citations, SKUs; dense wins on paraphrase/semantic queries; hybrid is the default in production.)
- Embedding model selection trade-offs: general-purpose vs. domain-fine-tuned, multilingual needs, context length, cost, self-hosted vs. API.
- Reranking: why retrieve top-20 then rerank down to top-3–5 instead of retrieving top-3–5 directly? (recall vs. precision — cheap first-stage retrieval casts a wide net, expensive cross-encoder reranker narrows with higher precision.)
- Query transformation techniques: HyDE (hypothetical document embeddings), query rewriting/expansion, multi-query retrieval, decomposition of complex questions into sub-queries.
- Advanced patterns: CRAG (corrective RAG — retrieval self-grading and fallback), Self-RAG (model decides when to retrieve), GraphRAG (knowledge-graph-based retrieval for multi-hop/relational questions — very relevant for "how does this policy interact with that regulation" enterprise questions).
- Handling "no relevant document found" gracefully — how do you make the system say "I don't know" instead of hallucinating an answer from weak context? (grounding-strict system prompt, retrieval confidence threshold, explicit fallback response, and log these as a metric to track over time.)

### 3.4 ⭐ Evaluating a full RAG pipeline (not just the LLM)
Break evaluation into stage-specific metrics — this is the answer interviewers are fishing for:
- **Retrieval stage**: context precision (fraction of retrieved chunks that are actually relevant), context recall (fraction of needed info that was retrieved at all), MRR/NDCG if you have relevance-labeled query sets.
- **Generation/grounding stage**: faithfulness (is every claim in the answer supported by retrieved context — checks for hallucination), answer relevancy (does the answer actually address the question, independent of correctness), and correctness against a gold answer if you have one.
- **Robustness**: noise sensitivity (how much do wrong claims increase when irrelevant context is injected — measures how gracefully the system degrades).
- **End-to-end / business metrics**: task success rate, citation accuracy (do citations actually point to the claim they support), latency, cost per query, escalation rate to humans.
- **Tooling**: RAGAS, TruLens, Arize Phoenix, LangSmith evaluators, or custom LLM-as-judge rubrics. Know that automated LLM-judge scores are indicative, not sufficient — you still need periodic human evaluation on a sampled slice, especially before shipping a change.
- **Debugging methodology** (a favorite scenario question): "Users report bad answers — walk me through your debugging process." Answer: separate the retrieval failure from the generation failure before touching anything — inspect the retrieved chunks first (Are they relevant? Is the index stale? Did ingestion fail?); only if retrieval is good but the answer is still wrong do you suspect prompt/grounding/hallucination, and fix with a stronger grounding instruction, citations requirement, or reranking.
- Access-control testing: for enterprise RAG, explicitly test that a user cannot retrieve documents outside their permission scope — via direct questions, indirect/creative questions, and prompt-injection-style attempts. Metadata-based filtering must happen *before* retrieval, not as a post-hoc output filter.
- Freshness/staleness: how do you evaluate and monitor whether the index reflects the latest source documents (incremental ingestion, versioning, re-embedding only what changed)?

### 3.5 RAG vs fine-tuning vs long-context — know when to reach for each
- RAG: best for frequently-changing facts, need for citations/traceability, large corpora that don't fit in context, cheaper to maintain than fine-tuning.
- Fine-tuning: best for teaching a style/format/behavior, domain-specific reasoning patterns, or reducing prompt length/cost at scale — not a good tool for injecting frequently-changing facts (they go stale, and you can't audit "why did it say that" as cleanly).
- Long-context models: useful for deep single-document reasoning, but RAG remains cheaper and more controllable at enterprise scale, and long-context alone doesn't solve "lost in the middle" or provenance/audit requirements.
- These are not mutually exclusive — a mature system often uses all three together (RAG for facts + fine-tuning for domain style/behavior + long context for deep single-doc analysis tasks).

---

## 4. ⭐ Production LLM Engineering / LLMOps / Observability

### 4.1 Why LLM production is different from classic MLOps
- LLM apps are driven by prompts, not training data; outputs are non-deterministic; quality can't be captured by a single accuracy metric; agents add multi-step reasoning and tool calls that must be traced end-to-end (this sub-discipline is often called "AgentOps").

### 4.2 ⭐ Monitoring, tracing, and debugging non-deterministic behavior
- **How do you monitor, trace, and debug non-deterministic LLM behaviors in production?** Structure your answer around four layers:
  1. **Full request tracing**: every request produces a trace with spans for each stage (retrieval, prompt assembly, LLM call, tool calls, post-processing). You need the *exact* prompt sent, not just the final output, because the same input can yield different outputs depending on retrieved context, model version, and temperature.
  2. **Output-quality monitoring, not just infra monitoring**: track hallucination rate, faithfulness score, task success rate, and user feedback/thumbs signals as first-class metrics next to latency/error rate/cost.
  3. **Drift detection**: track moving averages of eval scores over time; alert on a sudden dip (which might mean the model provider silently changed model weights, the retrieval corpus went stale, or user query patterns shifted).
  4. **Root-cause workflow for a specific bad trace**: inspect the retrieval span first (right documents?), then the prompt span (did anything truncate/drift?), then the generation span (grounded in context or hallucinated?) — walk the trace like you'd walk a stack trace in classic debugging.
  5. **Turning failures into a flywheel**: capture production traces with negative feedback/low scores → curate into a "hard examples" eval/regression set → use to test prompt or model changes before rollout → this closes the loop and prevents regressions.
- Tools to namedrop with understanding, not just as buzzwords: LangSmith, Arize Phoenix, traceloop/OpenLLMetry (OpenTelemetry-based), Comet Opik, Maxim AI, Weights & Biases Weave, MLflow (LLMOps support). Know that the underlying primitive across all of them is **trace → span**, borrowed from distributed tracing/OpenTelemetry.
- Why can't you rely on the model's own chain-of-thought as a faithful audit trail? (CoT can be post-hoc rationalization, not the actual causal process — a known limitation; decision traces need to be built from actual tool calls/evidence used, not just narrated reasoning.)
- Reproducibility: since LLM outputs vary run to run, how do you write meaningful regression tests? (fix temperature/seed where possible for deterministic checks; for genuinely open-ended outputs use rubric-based or LLM-judge evaluation with a tolerance band, not exact-match assertions; track score distributions over many runs, not single runs.)

### 4.3 Prompt & version management
- How do you version prompts safely in production, roll out a prompt change gradually, and roll back quickly if quality regresses? (prompt registry with versioning, canary/shadow deployment comparing old vs new prompt on live traffic against your eval set, feature-flag style rollout.)
- How do you handle a silent model provider update (e.g., GPT/Claude version bump) changing your system's behavior without any code change on your side? (pin model versions where offered; monitor eval scores continuously so silent regressions are caught quickly; maintain your own eval suite independent of the vendor's claims.)

### 4.4 Evaluation at scale (beyond RAG-specific evals above)
- Golden dataset construction and maintenance — where do golden examples come from (production traces + human curation + synthetic edge cases), and how do you keep the set from going stale?
- LLM-as-judge: benefits (scales, cheap, flexible) vs. pitfalls (judge bias toward verbose answers, position bias, judge model correlated errors with the system under test if same family) — mitigations (multiple judges, rubric anchoring, periodic human calibration).
- Online vs. offline evaluation: offline evals gate releases (regression testing against golden set); online evals (implicit signals — user edits, thumbs, escalation rate, task completion) catch what offline sets miss.
- How do you build an eval harness for an *agentic* task (not single-turn QA)? — need trajectory-level metrics (did it call the right tools, in a reasonable order, without unnecessary steps) in addition to final-outcome metrics; tools like RAGAS extend awkwardly here — often you need custom rubric-based trajectory scoring.

### 4.5 Cost, latency, and inference optimization ⭐ (systems-adjacent, very likely if role touches infra)
- Prefill vs. decode phases of inference: prefill is compute-bound (processes the whole prompt at once, determines time-to-first-token); decode is memory-bandwidth-bound (token-by-token generation).
- KV cache: what it is, why it dominates memory at scale, and PagedAttention (vLLM) as the fix for fragmentation.
- Continuous/dynamic batching vs. static batching — why continuous batching dramatically improves throughput under variable-length requests.
- Quantization: INT8 (near-free quality loss, ~2x memory reduction) vs. INT4/AWQ (~4x memory reduction, noticeable quality loss on complex tasks like code) vs. FP8 on H100-class hardware (near BF16 quality, ~50% memory reduction). Always validate on your own eval suite before trusting benchmark numbers.
- Speculative decoding: use a small draft model to propose tokens, verify with the large model — cuts time-to-first-token/latency substantially for single-user low-batch scenarios.
- Prefix/prompt caching: when many requests share a system prompt (typical in enterprise/agentic apps), caching the KV state for the shared prefix cuts time-to-first-token significantly — essentially free throughput.
- Model routing: send easy/cheap queries to a small model, escalate to a large model only when needed (a classifier or confidence signal decides) — major cost lever in production agentic systems.
- Application-layer cost levers you control even on hosted APIs (OpenAI/Anthropic): context compression (summarize/trim history before each call), prompt caching (provider-level), and model routing — these matter more than infra tricks when you don't own the serving stack, which is the likely case if Nablon is building on top of OpenAI as a Select Partner.
- Semantic caching: cache responses keyed by embedding similarity of the query, not exact string match, to reuse answers for near-duplicate queries — know the risk (returning a stale/slightly-wrong cached answer for a "similar but different enough" query) and mitigations (similarity threshold tuning, cache invalidation on source data change).

---

## 5. ⭐ Security: Prompt Injection & Agent Safety

### 5.1 Threat model — know the taxonomy
- Direct prompt injection: user directly tries to override system instructions ("ignore previous instructions...").
- Indirect prompt injection: malicious instructions hidden in *external* content the agent processes (a fetched webpage, an email, a PDF, a tool's return value) — this is the dominant real-world risk for agentic systems because the agent treats retrieved content as trusted context by default.
- Goal hijacking / objective exploitation: adversarial input tries to redefine the agent's objective mid-task.
- Excessive agency: agent has more permissions/tool access than the task requires, so a successful injection has a large blast radius.
- Confused deputy problem: agent has legitimate access to a sensitive action (e.g., "send email," "call API with credentials") and gets tricked into using that legitimate access for an attacker's goal — critically, *no rule is broken*, so denylist/keyword filters don't catch it.

### 5.2 ⭐ "How would you mitigate prompt injection or secure an agent against malicious inputs?" — layered answer
1. **Least privilege on tools**: every agent/role gets only the tools and data scopes it needs for its task — never a single agent with blanket access to everything.
2. **Treat all retrieved/tool-returned content as untrusted**, exactly like user input — never let content fetched from the web, a document, or another agent silently expand the agent's effective instructions.
3. **Dual-LLM / privileged-quarantine pattern** (Simon Willison's pattern, worth naming): a privileged LLM holds the tools but never directly reads untrusted content; a quarantined LLM reads the untrusted content and can only pass back structured, constrained summaries/labels — this breaks the path an injected instruction needs to reach an actor with real permissions.
4. **Action screening / intent-consistency check**: before executing a sensitive tool call, check the proposed action against the *original user goal* (not the intermediate agent reasoning) — catches actions that drifted due to injected instructions mid-trajectory.
5. **Structured input/output boundaries**: enforce strict schemas (Pydantic/JSON schema) at every tool boundary; reject or sanitize anything that doesn't conform, rather than trusting free text.
6. **Sandboxing / execution isolation** for any code-execution or shell-access tool: container isolation as a baseline; for higher-risk workloads use stronger isolation (gVisor, Kata Containers, Firecracker microVMs) — and crucially, isolate at the **process/kernel level with an egress network allowlist**, because an AST/keyword denylist on generated code is not a security boundary (attackers reach banned capabilities through allowlisted libraries, e.g., pandas' `read_pickle` or numpy's `allow_pickle=True` achieve code execution without ever "using" a banned name). Also: untrusted content + tool with network access = potential data exfiltration regardless of what the interpreter itself permits, so an egress allowlist (default-deny, explicit allow) matters as much as sandboxing the interpreter.
7. **Human approval gates on irreversible/high-value actions** (financial transactions, external emails, data deletion) — the single most reliable backstop.
8. **Continuous red-teaming**: systematically test the agent for prompt leakage, jailbreak, goal hijacking, tool-discovery abuse (does it reveal available tools to unauthorized users?), SSRF via tool misuse, and broken function-level authorization — frameworks like promptfoo's red-team plugins are worth knowing by name.
9. **Defense in depth, not a silver bullet**: explicitly say in your answer that a "guardrail LLM" is itself an LLM and is itself injectable — it's one layer, not a replacement for least-privilege scopes, structured boundaries, and human approval on destructive actions.

### 5.3 Data privacy / enterprise-specific security (directly relevant to Nablon)
- How do you ensure an agent operating across multiple enterprise data sources doesn't leak data across permission boundaries? (row/document-level access control enforced *before* retrieval via metadata filters tied to the requesting user's actual permissions, not just prompt-level instructions telling the model to "only use authorized data" — that instruction alone is not a security control.)
- What does it mean to run "inside the customer's firewall" / "locally-deployed" from a security and engineering standpoint, and why would an enterprise require it? (data sovereignty, no data leaving customer infra, avoiding third-party model provider data retention — directly maps to Nablon's local GRPO-trained engine offering; be ready to discuss what changes technically when you can't call an external API — need self-hosted inference, your own eval/serving stack, more ops burden.)
- PII handling in logs/traces: how do you get full observability (which you need for debugging) while not leaking sensitive data into logging/observability systems? (redaction/tokenization pipelines before traces are persisted, scoped access to raw traces, retention policies.)

---

## 6. Model & ML Fundamentals (breadth, lower probability but be ready)

### 6.1 Core LLM/transformer concepts (grounding-level, likely quick-fire)
- Self-attention, why transformers parallelize better than RNNs, positional encoding, why context length is quadratic-cost in vanilla attention (and how techniques like FlashAttention, sliding-window attention, and grouped-query attention address this).
- Tokenization basics (BPE), why tokenization affects cost and multilingual performance.
- Temperature, top-p/top-k sampling, and how they affect determinism and creativity trade-offs.
- Embeddings 101: what a vector embedding represents, cosine similarity vs. dot product vs. Euclidean distance for retrieval, why embedding dimensionality and model choice matter for cost/latency/accuracy trade-offs.

### 6.2 Fine-tuning & alignment — since Nablon explicitly uses RL/GRPO
- SFT vs. RLHF vs. DPO vs. GRPO vs. RLVR — know the lineage and why each was introduced:
  - **SFT**: supervised fine-tuning on demonstrations — cheap, but caps out at the quality of the demonstrations.
  - **RLHF (PPO-based)**: trains a separate reward model on human preference data, then optimizes the policy against it with PPO, using a KL penalty to prevent drifting too far from the base model. Downsides: needs a costly, imperfect reward model (risk of reward hacking); PPO needs a value network of comparable size to the policy — heavy memory/compute.
  - **DPO**: reward-free — directly optimizes the policy to increase probability of preferred responses vs. rejected ones from pairwise preference data, skipping the separate reward model and the RL loop entirely — simpler and more stable, but needs good preference-pair data.
  - **GRPO (Group Relative Policy Optimization)**: samples a *group* of G outputs per prompt, scores each (via a reward model or, in RLVR, a rule-based/verifiable reward), and uses the **relative** advantage within the group (normalized by group mean/std) instead of a learned value network — removes the separate critic network entirely, cutting memory/compute cost while remaining stable via KL regularization. This is why GRPO scales well for reasoning-heavy fine-tuning (it's the technique behind DeepSeek-R1/DeepSeekMath).
  - **RLVR (RL with Verifiable Rewards)**: contrasts with RLHF's subjective learned reward model — uses an *objective, programmatic verifier* (did the code pass tests? is the math answer correct?) as the reward signal. Works great for math/code/logic; doesn't directly apply to open-ended subjective tasks ("what's the best vacation destination"), which is why it's typically combined with RLHF/DPO for the subjective slice of behavior.
  - **Why this matters for Nablon specifically**: their "local GRPO-trained LLM engine" and "RL environments + continuous feedback loops" language strongly suggests they're building **task-specific reward signals from real enterprise outcomes** (e.g., did the supply chain decision actually reduce cost, was the compliance flag actually correct) and using GRPO-style training to improve a locally-deployed model against those signals over time, rather than relying purely on prompting a frontier model. Be ready to talk conceptually about **how you'd design a reward function for a business outcome** (e.g., verifiable rewards where possible — did the transaction reconcile — combined with a learned preference signal where outcomes are subjective), and the risk of reward hacking if the reward proxy doesn't perfectly capture the real business goal.
- Catastrophic forgetting risk when fine-tuning, and why KL regularization / LoRA-style parameter-efficient fine-tuning helps limit drift from the base model's general capabilities.
- When would you choose fine-tuning + RL over just better prompting + RAG? (when you need consistent behavior at lower per-call cost/latency at massive scale, when you need domain-specific reasoning that a system prompt can't reliably induce, or when you need to bake in a company's specific decision policy learned from historical outcomes.)

### 6.3 Classic ML groundwork (low probability, but a couple quick questions are possible as a sanity filter)
- Bias-variance trade-off, overfitting/regularization, precision/recall/F1 and when each metric matters, why accuracy is a bad metric for imbalanced problems, train/val/test discipline and data leakage.
- Be ready to briefly explain backprop and gradient descent intuitively — you likely won't derive it, but "I can't explain what a gradient is" would be a red flag for an "AI engineering" title.

---

## 7. ⭐ Systems / Backend / Python Concurrency

### 7.1 Asyncio & the event loop — core mental model
- What is the event loop, concretely? (a single-threaded loop that manages a queue of coroutines/tasks and switches between them at `await` points when a coroutine is waiting on I/O — it's cooperative multitasking, not preemptive; nothing runs "in parallel" on CPU, concurrency comes from overlapping I/O wait time.)
- `async def` vs `def` — when does using `async def` actually help vs. hurt? (Helps for I/O-bound work — network/DB calls, external API calls to LLM providers. Hurts if you put CPU-bound or blocking sync code inside an `async def` function — that blocks the *entire* event loop, stalling every other concurrent request, not just the current one. This is the single most common production bug in async Python services.)
- In FastAPI specifically: a `def` (sync) endpoint gets automatically offloaded to a thread pool (AnyIO's worker thread pool, default ~40 threads/process) so it doesn't block the event loop — but that means a slow sync endpoint caps your effective throughput at roughly (thread pool size / per-request latency), and request 41 queues rather than erroring. Know that you can raise this limit but there's a ceiling where adding more workers/processes beats adding more threads.
- `asyncio.gather` vs. `asyncio.as_completed` vs. `asyncio.wait` — when to use each; how to bound concurrency (semaphores) so you don't fan out 10,000 concurrent LLM calls and blow your rate limit or memory.
- Why calling a blocking LLM SDK call synchronously inside an async agent loop is a classic mistake, and how you'd fix it (use the provider's async client, or wrap the sync call in `run_in_executor`/a thread pool if no async client exists).
- Cancellation and timeouts in asyncio — how do you enforce a hard timeout on an LLM call or an agent step without leaking the underlying task/connection?
- Backpressure: how do you prevent an agent orchestrator from overwhelming downstream systems (LLM API, vector DB, internal services) under burst load? (semaphores/concurrency limits, queueing with bounded size, exponential backoff + jitter on retries, circuit breakers.)

### 7.2 FastAPI-specific
- Dependency injection pattern in FastAPI and why you'd use it for DB sessions / auth / shared clients (e.g., a shared async LLM client) per request.
- Streaming responses for LLM output (Server-Sent Events / `StreamingResponse`) — why you'd stream tokens back to a client instead of waiting for the full generation, and the engineering implications (can't easily post-validate the full output before it's shown to the user; need mid-stream moderation/guardrail strategies if you want to catch bad output before it fully renders).
- Async database access: async drivers (asyncpg, motor) + why you never share an `AsyncSession` across concurrent requests, and how connection pool sizing multiplies across worker processes (`pool_size * num_workers` — a common production misconfiguration that exhausts the DB's `max_connections`).
- Background tasks vs. a real task queue (Celery/RQ/Arq) — when is FastAPI's built-in `BackgroundTasks` insufficient for a long-running agent job? (no retry/persistence/observability if the process crashes mid-task; a real durable task queue or workflow engine is needed for anything that must survive a restart or needs retries/backoff.)
- Idempotency keys on POST endpoints that trigger agent actions — why they matter when a client might retry a request that already triggered a side effect (e.g., sending an email, placing an order).

### 7.3 Broader systems/distributed topics that show up in "design a production agent platform" rounds
- Message queues (Kafka/RabbitMQ/SQS) for decoupling agent steps, especially for long-running or human-in-the-loop workflows where a step might pause for hours/days waiting on approval.
- Workflow orchestration engines (Temporal, Airflow, Prefect, or LangGraph's own persistence) for durable, resumable multi-step agent execution that survives process restarts — a very likely topic given Nablon needs auditable, resumable, long-running enterprise workflows.
- Caching layers (Redis) for semantic caching, session state, and rate-limit counters.
- Horizontal scaling of a stateless orchestrator vs. where state must live (external store, not in-process) so any worker can pick up any task.
- Observability stack basics: structured logging, distributed tracing (OpenTelemetry spans), metrics (Prometheus/Grafana) — and how these compose with LLM-specific observability (traces need to carry both infra spans *and* LLM-specific spans like prompt/completion/token count/eval score).

---

## 8. System Design Case Studies (practice whiteboarding these end-to-end)

Pick 3–4 of these and actually sketch them (boxes and arrows, plus failure modes) before the interview:

1. **Design an enterprise compliance-monitoring agent** that reads incoming contracts/transactions, flags policy violations, and escalates to a human — cover ingestion, RAG over policy documents, decision trace logging, human approval gate, and audit trail storage.
2. **Design a multi-agent supply-chain optimization system** where a planner agent decomposes a goal ("reduce stockouts for SKU X"), delegates to a data-retrieval agent (ERP/inventory APIs) and a forecasting agent, and a supervisor agent reconciles conflicting recommendations before presenting to a human.
3. **Design a RAG system over dense financial PDFs** (10-Ks, invoices with multi-page tables) for an analyst-facing Q&A tool — cover layout-aware parsing, table-as-atomic-chunk strategy, hybrid retrieval, and a "cite your source cell/row" requirement.
4. **Design the observability stack** for a fleet of production agents across multiple enterprise customers — cover per-tenant trace isolation, PII redaction before logging, drift alerting, and a feedback loop from flagged traces back into your eval/regression suite.
5. **Design a customer-facing support agent** with tool access to account systems — cover prompt injection defense (content from tickets/emails is untrusted), tiered escalation to humans, and rate limiting/cost control.
6. **Design an agent platform that scales to thousands of concurrent agent sessions** — cover orchestrator statelessness, external state store, queueing, autoscaling, and per-tenant isolation/rate limits so one customer's runaway agent doesn't degrade another's.
7. **Design an evaluation and release pipeline** for shipping a prompt/model change to a production agent — cover golden set regression testing, shadow/canary rollout, automated + human eval gates, and rollback triggers.

For every one of these, be ready to answer the interviewer's inevitable follow-ups: *"What's the failure mode you're most worried about?"* and *"How would you know if this was working, three months after launch?"* — have a real answer (a specific metric + a specific alert), not a vague "we'd monitor it."

---

## 9. Behavioral / Judgment Questions

These map directly to what Nablon's own hiring language emphasizes ("architectural rigor," "operator-grade precision," ability to defend design choices to enterprise stakeholders).

- Tell me about a time a production LLM/agent system failed in an unexpected way. What did you do, and what did you change afterward?
- Tell me about a trade-off you made between model performance/capability and safety/reliability.
- Describe a time you had to explain a complex AI system's behavior (or a failure) to a non-technical stakeholder. How did you handle it?
- Tell me about a time you disagreed with a teammate or stakeholder on a technical approach (e.g., framework choice, how much autonomy to give an agent) — how was it resolved?
- Describe your approach to shipping an agentic feature you weren't 100% sure was reliable yet. How did you de-risk it? (staged rollout, human oversight, feature-flagging, shadow mode)
- Tell me about a time you had to pivot your technical approach after something failed to perform as expected in production.
- How do you decide how much autonomy to give an agent for a given task? (walk through a risk/reversibility framework, not a gut feeling)
- What's a mistake you made in an ML/AI system that taught you something about production reliability?

---

## 10. Quick-fire glossary (skim right before the interview)

- **ReAct** — Reason+Act interleaved agent loop.
- **RAG** — Retrieval-Augmented Generation.
- **RAGAS** — RAG evaluation framework (faithfulness, context precision/recall, answer relevancy, noise sensitivity).
- **HyDE** — Hypothetical Document Embeddings, a query-transformation retrieval technique.
- **CRAG / Self-RAG / GraphRAG** — advanced RAG variants (corrective retrieval, model-decides-when-to-retrieve, graph-based multi-hop retrieval).
- **PPO / DPO / GRPO / RLVR** — RL fine-tuning families (see section 6.2).
- **AgentOps** — LLMOps extended to multi-step agentic tracing/eval/governance.
- **Dual-LLM pattern** — privileged LLM (has tools, never reads untrusted content) + quarantined LLM (reads untrusted content, can't act) — a prompt-injection defense architecture.
- **Confused deputy problem** — an agent's legitimate permissions get used for an attacker's goal without breaking any explicit rule.
- **PagedAttention / KV cache** — memory management technique behind vLLM's efficient serving.
- **Speculative decoding** — small draft model proposes tokens, large model verifies, cutting latency.
- **Prefix/prompt caching** — reusing cached KV state for a shared prompt prefix across requests.
- **Event loop** — the cooperative-multitasking scheduler underlying asyncio/FastAPI concurrency.
- **Idempotency key** — mechanism to make retried side-effecting operations safe.
- **Decision trace** — an auditable record of what evidence/tools/rules an agent used to reach a decision (core to Nablon's stated product).

---

## 11. Study Plan

### If you have ~1 week
- Day 1–2: Sections 2 (Agentic Design) and 3 (RAG) — rehearse the "framework" answers out loud, sketch the case studies in section 8.
- Day 3: Section 4 (Production/LLMOps) + Section 5 (Security) — these two together are the "have you actually run this in prod" filter.
- Day 4: Section 7 (Systems/Async/FastAPI) — do a few small hands-on asyncio/FastAPI exercises if it's been a while (write a small async endpoint that calls an LLM API concurrently with a semaphore-bounded fan-out).
- Day 5: Section 6 (Model/ML/RL fundamentals, especially GRPO/RLVR since it's literally in Nablon's stack) + Section 9 (Behavioral) — prep 3–4 concrete stories with specifics (metrics, what broke, what you changed).
- Day 6: Full run-through of all case studies in Section 8 out loud, timed to ~10 minutes each.
- Day 7: Light review + rest. Re-read Section 0 and 10.

### If you have ~3 days
- Day 1: Sections 2, 3, 5 (agentic design + RAG + security — this is the highest-yield combination for this specific company).
- Day 2: Sections 4 and 7 (production/observability + systems) + one case study end-to-end.
- Day 3: Section 6 (RL/GRPO conceptual fluency) + behavioral prep + skim section 10 the morning of.

---

## 12. Questions worth asking them (signals you understand their business)

- "How do you currently structure human-in-the-loop approval for higher-risk agent actions — is it risk-tiered, or a blanket review step?"
- "For the locally-deployed model engine — what does your eval/reward pipeline look like for turning real customer outcomes into training signal?"
- "How do you handle decision-trace auditability when a workflow spans multiple agents — is there a single source of truth for 'why did the system do this'?"
- "What does your current observability stack look like for catching drift or silent regressions across customer deployments?"
- "How opinionated is the team about build-vs-buy on orchestration frameworks, given the auditability requirements in regulated verticals like healthcare?"

Good luck — given the company's own description of itself, if you can speak fluently about (1) multi-agent error containment, (2) enterprise RAG on messy documents, (3) prompt-injection defense with least-privilege tool design, and (4) why they'd bother with GRPO/RLVR on a locally-hosted model instead of just prompting a frontier model, you will be ahead of most candidates.