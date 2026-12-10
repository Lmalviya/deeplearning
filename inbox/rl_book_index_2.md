Alignment from Feedback
5 Preference Modeling and Reward Models 93
5.1 What a reward model is for 
5.2 Bradley–Terry and its relatives - 94
5.3 Architecture and training - 98
5.4 Accuracy ceilings and calibration - 101
5.5 Systematic biases - 104
5.6 Generative reward models and LLM-as-judge - 107
Alignment from Feedback 91
5 Preference Modeling and Reward Models 93
5.1 What a reward model is for - 93
5.2 Bradley–Terry and its relatives - 94
5.3 Architecture and training - 98
5.4 Accuracy ceilings and calibration - 101
5.5 Systematic biases - 104
5.6 Generative reward models and LLM-as-judge - 107
6.8 Why not value-based or model-based methods? - 133
Chapter Summary - 134
7 RLHF in Practice 137
7.1 The canonical pipeline and what it costs - 138
7.2 KL in the reward or KL in the loss - 139
7.3 Reward post-processing - 143
7.4 Advantage and return processing - 146
7.5 The implementation-details literature - 148
7.6 Diagnostics, and what a healthy run looks like - 149
7.7 Hyperparameters that actually matter - 152
7.8 Iterative and online RLHF - 154
7.9 What replaced this, and what it is still for - 155
8 Direct Alignment Algorithms 167
8.1 From reward to policy without reinforcement learning - 167
8.2 What DPO is, and what it is not - 170
8.3 The design space: one framework, fifty algorithms - 172
8.4 The catalogue, by pathology - 174
8.5 Likelihood displacement - 177
8.6 Length - 179
8.7 Coverage, over-optimization, and χPO - 182
8.8 Granularity: below and above the pair - 183
8.9 Reference policies - 184

8 Direct Alignment Algorithms 167
8.1 From reward to policy without reinforcement learning - 167
8.2 What DPO is, and what it is not - 170
8.3 The design space: one framework, fifty algorithms - 172
8.4 The catalogue, by pathology - 174
8.5 Likelihood displacement - 177
8.6 Length - 179
8.7 Coverage, over-optimization, and χPO - 182
8.8 Granularity: below and above the pair - 183
8.9 Reference policies - 184
Reasoning 215
10 Reasoning and Test-Time Compute 217
10.1 Chain of thought as computation, not explanation - 217
10.2 The inference-compute axis - 219
10.3 Aggregation without a verifier: self-consistency - 221
10.4 Aggregation with a verifier: best-of-n - 225
10.5 Verifiers are worth more than generators - 231
10.6 Search over partial solutions - 233
10.7 Sequential revision and self-correction - 236
10.8 Trading training compute for inference compute - 237
10.9 The bridge to Part III - 240

11 Reinforcement Learning with Verifiable Rewards 249
11.1 The setting - 249
11.2 Group-relative policy optimization - 251
11.3 R1-Zero: outcome reward on a base model - 253
11.4 The full R1 pipeline - 255
11.5 An independent replication with different choices - 256
11.6 Reward design for verifiable tasks - 257
11.7 A minimal working recipe - 259
11.8 Signals that the reward is not what you think - 260

11 Reinforcement Learning with Verifiable Rewards 249
11.1 The setting - 249
11.2 Group-relative policy optimization - 251
11.3 R1-Zero: outcome reward on a base model - 253
11.4 The full R1 pipeline - 255
11.5 An independent replication with different choices - 256
11.6 Reward design for verifiable tasks - 257
11.7 A minimal working recipe - 259
11.8 Signals that the reward is not what you think - 260
13 Credit Assignment and Process Supervision 287
13.1 The problem, stated precisely - 287
13.2 Process reward models - 290
13.3 Implicit and derived process rewards - 294
13.4 Monte-Carlo prefix values - 297
13.5 Segment-level and turn-level credit - 301
13.6 Tree-structured rollouts and shared prefixes - 303
13.7 Does finer credit actually help? - 305
13.8 Credit assignment as an inference-time or a training-time choice - 307
Chapter Summary - 308
14 What Does Reinforcement Learning Actually Teach? 313
14.1 The question, made precise - 314
14.2 The pessimistic case - 317
14.3 Diversity and mode collapse - 320
14.4 The optimistic case - 322
14.5 The 2026 resolution - 323
14.6 When sharpening hurts, characterized - 326
14.7 Should pass@k be an objective? - 329
14.8 Reinforcement learning versus distillation - 331
14.9 What to conclude, and how to measure it for your own model - 333
Agency 367
16 From Reasoning to Agency 369
16.1 What changes, precisely - 369
16.2 The token-level POMDP - 372
16.3 The turn-level MDP - 376
16.4 Observation masking - 380
16.5 Credit assignment across turns - 385
16.6 The horizon is endogenous - 387
16.7 New failure modes - 389
16.8 Curriculum over horizon - 390
16.9 A minimal agentic training loop - 392
16.10Roadmap for Part IV - 393

17 Tool-Integrated Reinforcement Learning 401
17.1 Why tools change the ability frontier - 401
17.2 The interleaving pattern and its variants - 403
17.3 Search and retrieval agents - 406
17.4 Code and computation tools - 408
17.5 Reward design for tool use - 410
17.6 How many tool calls? - 412
17.7 Deep research agents - 414
17.8 Environment observations as dense supervision - 416
17.9 What a tool-RL stack must provide - 418
17.10What is genuinely known - 421
Chapter Summary - 421
18 Long-Horizon Agentic Reinforcement Learning 433
18.1 The four constraints, quantified - 433
18.2 Reward sparsity at a hundred turns - 435
18.3 Turn-level credit assignment - 438
18.4 Context length and history management - 442
18.5 Rollout cost and the straggler problem - 447
18.6 Variance and stability - 450
18.7 Horizon curricula - 452
18.8 What is known and what is not - 453
19 Environments, Sandboxes, and Task Supply 463
19.1 The environment is part of the reward function - 463
19.2 An anatomy of environment classes - 465
19.3 Isolation, and the arithmetic of a sandbox pool - 466
19.4 Determinism, and what nondeterminism costs a group-relative estimator471
19.5 Verification inside the environment - 473
19.6 Learned environments and world models - 475
19.7 Task supply is the actual bottleneck - 477
19.8 Fleets, hubs, and what standardization buys - 479
19.9 Validating a new environment before you train on it - 481
Chapter Summary - 481
20 Multi-Agent Training and Self-Play 489
20.1 What “multi-agent” denotes - 489
20.2 Formalisms, and the part that does not transfer - 491
20.3 Credit assignment across agents - 492

20.4 Training patterns in use, and how each fails - 498
20.5 Communication as an action, and what it conceals - 500
20.6 Self-play in the agentic setting - 502
20.7 Debate, critique, and verification games - 504
20.8 The arithmetic of a multi-agent rollout - 505
20.9 When to train multi-agent at all - 506