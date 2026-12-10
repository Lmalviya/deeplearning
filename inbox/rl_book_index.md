3 Training Overview 21
3.1 Problem Formulation . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 21
3.1.1 A Simple Example: The Thermostat . . . . . . . . . . . . . . . . . . . 22
3.1.2 Classic RL Example: CartPole . . . . . . . . . . . . . . . . . . . . . . 23
3.1.3 Manipulating the Standard RL Setup . . . . . . . . . . . . . . . . . . 24
3.1.4 Fine-Tuning and Regularization . . . . . . . . . . . . . . . . . . . . . . 25
3.1.5 Optimization Tools . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 26
3.1.6 Subtle Advantages of RL in Post-Training Language Models . . . . . . 27
3.2 Canonical Training Recipes . . . . . . . . . . . . . . . . . . . . . . . . . . . . 27
3.2.1 InstructGPT: Foundational RLHF Tools . . . . . . . . . . . . . . . . . 27
3.2.2 Tülu 3: Introducing RLVR to Instruct Models . . . . . . . . . . . . . 28
3.2.3 DeepSeek R1: Scaling RLVR for Reasoning . . . . . . . . . . . . . . . 29
3.2.4 Transition to MOPD and Agents . . . . . . . . . . . . . . . . . . . . . 30
4 Instruction Fine-Tuning 33
4.1 Chat Templates and the Structure of Instructions . . . . . . . . . . . . . . . . 33
4.2 Best Practices for Instruction Tuning . . . . . . . . . . . . . . . . . . . . . . . 36
4.3 Implementation Details . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 36
4.4 Suggested Experiments . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 37
5 Reward Modeling 39
5.1 Training a Bradley-Terry Reward Model . . . . . . . . . . . . . . . . . . . . . 39
5.1.1 The Default Reward Model Architecture . . . . . . . . . . . . . . . . . 42
5.1.2 Implementation Example . . . . . . . . . . . . . . . . . . . . . . . . . 42
5.2 Outcome Reward Models . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 44
5.3 Process Reward Models . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 47
5.4 Comparing Reward Model Types (and Value Functions) . . . . . . . . . . . . 49
5.4.1 Inference Across Reward Model Types . . . . . . . . . . . . . . . . . . 51
5.5 Other Reward Model Variants . . . . . . . . . . . . . . . . . . . . . . . . . . . 52
5 Reward Modeling 39
5.1 Training a Bradley-Terry Reward Model . . . . . . . . . . . . . . . . . . . . . 39
5.1.1 The Default Reward Model Architecture . . . . . . . . . . . . . . . . . 42
5.1.2 Implementation Example . . . . . . . . . . . . . . . . . . . . . . . . . 42
5.2 Outcome Reward Models . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 44
5.3 Process Reward Models . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 47
5.4 Comparing Reward Model Types (and Value Functions) . . . . . . . . . . . . 49
5.4.1 Inference Across Reward Model Types . . . . . . . . . . . . . . . . . . 51
5.5 Other Reward Model Variants . . . . . . . . . . . . . . . . . . . . . . . . . . . 52
6 Reinforcement Learning 56
6.1 The Role of Reinforcement Learning in RLHF . . . . . . . . . . . . . . . . . . 56
6.2 Policy Gradient Algorithms . . . . . . . . . . . . . . . . . . . . . . . . . . . . 58
6.2.1 Deriving the Policy Gradient . . . . . . . . . . . . . . . . . . . . . . . 59
6.2.2 Vanilla Policy Gradient . . . . . . . . . . . . . . . . . . . . . . . . . . 62
6.2.3 REINFORCE . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 62
6.2.4 REINFORCE Leave One Out (RLOO) . . . . . . . . . . . . . . . . . . 63
6.2.5 Proximal Policy Optimization (PPO) . . . . . . . . . . . . . . . . . . 64
6.2.6 Understanding the PPO Objective . . . . . . . . . . . . . . . . . . . . 67
6.2.7 Value Functions and PPO . . . . . . . . . . . . . . . . . . . . . . . . . 70
6.2.8 Group Relative Policy Optimization (GRPO) . . . . . . . . . . . . . . 72
6.2.9 Group Sequence Policy Optimization (GSPO) . . . . . . . . . . . . . . 75
6.2.10 Clipped Importance Sampling Policy Optimization (CISPO) . . . . . 76
6.2.11 Comparing Algorithms . . . . . . . . . . . . . . . . . . . . . . . . . . . 77
6.3 Implementation . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 79
6.3.1 Policy-Gradient Basics . . . . . . . . . . . . . . . . . . . . . . . . . . . 80
6.3.2 Loss Aggregation Tradeoffs . . . . . . . . . . . . . . . . . . . . . . . . 81
6.3.3 Asynchronous RL Systems . . . . . . . . . . . . . . . . . . . . . . . . . 84
6.3.4 Truncated Importance Sampling . . . . . . . . . . . . . . . . . . . . . 86
6.3.5 Score Centering . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 88
6.3.6 Example: PPO . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 92
6.3.7 Example: GRPO . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 94
6.4 Auxiliary Topics . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 96
6.4.1 Generalized Advantage Estimation (GAE) . . . . . . . . . . . . . . . . 96
6.4.2 Double Regularization . . . . . . . . . . . . . . . . . . . . . . . . . . . 98
6.4.3 Further Reading . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 98
6.5 Suggested Experiments . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 99
7 Reasoning and Inference-Time Scaling 101
7.1 The Role of RLVR . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 101
7.2 The Origins of New Reasoning Models . . . . . . . . . . . . . . . . . . . . . . 105
7.2.1 Why Does RL Work Now? . . . . . . . . . . . . . . . . . . . . . . . . . 105
7.2.2 RL Training vs. Inference-Time Scaling . . . . . . . . . . . . . . . . . 105
7.2.3 The Future (Beyond Reasoning) of RLVR . . . . . . . . . . . . . . . . 106
7.3 Understanding Reasoning Training Methods . . . . . . . . . . . . . . . . . . . 106
7.3.1 Reasoning Research Before OpenAI o1 or DeepSeek R1 . . . . . . . . 107
7.3.2 Early Reasoning Models . . . . . . . . . . . . . . . . . . . . . . . . . . 107
7.3.3 Common Practices in Training Reasoning Models . . . . . . . . . . . . 109
7.4 Looking Ahead . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 111
8 Direct-Alignment Algorithms 113
8.1 Direct Preference Optimization . . . . . . . . . . . . . . . . . . . . . . . . . . 113
8.1.1 How DPO Works . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 113
8.1.2 DPO Derivation . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 115
8.2 Numerical Concerns, Weaknesses, and Alternatives . . . . . . . . . . . . . . . 120
8.3 Implementation Details . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 121
8.4 DAAs with Synthetic Preference Data . . . . . . . . . . . . . . . . . . . . . . 122
8.5 DAAs vs. RL: Online vs. Offline Data . . . . . . . . . . . . . . . . . . . . . . 123
8.6 Suggested Experiments . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 123
9 Rejection Sampling 125
9.1 Training Process, Step by Step . . . . . . . . . . . . . . . . . . . . . . . . . . 125
9.1.1 Generating Completions . . . . . . . . . . . . . . . . . . . . . . . . . . 126
9.1.2 Scoring Completions . . . . . . . . . . . . . . . . . . . . . . . . . . . . 126
9.1.3 Fine-Tuning . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 129
9.2 Implementation Details . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 129
9.3 Related: Best-of-N Sampling . . . . . . . . . . . . . . . . . . . . . . . . . . . 130
9.4 Suggested Experiments . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 130
10 The Nature of Preferences 132
10.1 When Preference Replaces Correctness . . . . . . . . . . . . . . . . . . . . . . 132
10.2 The Origins of RLHF and Preferences . . . . . . . . . . . . . . . . . . . . . . 133
10.3 Specifying Objectives: From Logic of Utility to Reward Functions . . . . . . . 133
10.4 Tools for Optimizing Utility . . . . . . . . . . . . . . . . . . . . . . . . . . . . 135
10.5 Complexity of Optimizing Preferences . . . . . . . . . . . . . . . . . . . . . . 136
11 Preference Data 138
11.1 Why We Need Preference Data . . . . . . . . . . . . . . . . . . . . . . . . . . 138
11.2 Collecting Preference Data . . . . . . . . . . . . . . . . . . . . . . . . . . . . 138
11.2.1 Interfaces . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 139
11.2.2 Rankings vs. Ratings . . . . . . . . . . . . . . . . . . . . . . . . . . . . 141
11.2.3 Multiturn Data . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 145
11.2.4 Structured Preference Data . . . . . . . . . . . . . . . . . . . . . . . . 146
11.2.5 Sourcing and Contracts . . . . . . . . . . . . . . . . . . . . . . . . . . 147
11.3 Bias: Things to Watch Out For in Data Collection . . . . . . . . . . . . . . . 149
11.4 Open Questions in RLHF Preference Data . . . . . . . . . . . . . . . . . . . . 149
12 Synthetic Data & Distillation 151
12.1 The Roles of Synthetic Data . . . . . . . . . . . . . . . . . . . . . . . . . . . . 151
12.2 Distillation with Synthetic Data . . . . . . . . . . . . . . . . . . . . . . . . . 152
12.3 The Path to On-Policy, Teacher-Student Distillation . . . . . . . . . . . . . . 153
12.3.1 Adapting Knowledge-Distillation for LMs . . . . . . . . . . . . . . . . 153
12.3.2 From Offline to On-Policy Distillation . . . . . . . . . . . . . . . . . . 155
12.3.3 Modern OPD Variants . . . . . . . . . . . . . . . . . . . . . . . . . . . 157
12.3.4 Suggested Experiments . . . . . . . . . . . . . . . . . . . . . . . . . . 158
12.4 AI Feedback . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 160
12.4.1 Balancing AI and Human Feedback Data . . . . . . . . . . . . . . . . 160
12.4.2 Building Specific LLMs for Judgment . . . . . . . . . . . . . . . . . . 161
12.5 Constitutional AI . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 162
12.5.1 Further Reading on CAI . . . . . . . . . . . . . . . . . . . . . . . . . . 163
12.6 Rubrics: Prompt-Specific AI Feedback for Training . . . . . . . . . . . . . . . 163
13 Tool Use and Function Calling 167
13.1 Tool-Use Overview . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 167
13.2 Interweaving Tool Calls in Generation . . . . . . . . . . . . . . . . . . . . . . 169
13.3 Multistep Tool Reasoning . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 171
13.4 Model Context Protocol . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 172
13.5 Implementation Details . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 173
14 Over-Optimization 176
14.1 Qualitative Over-Optimization . . . . . . . . . . . . . . . . . . . . . . . . . . 176
14.1.1 Managing Proxy Objectives . . . . . . . . . . . . . . . . . . . . . . . . 176
14.1.2 Over-Refusal and “Too Much RLHF” . . . . . . . . . . . . . . . . . . 179
14.2 Quantitative Over-Optimization . . . . . . . . . . . . . . . . . . . . . . . . . . 180
14.3 Misalignment and the Role of RLHF . . . . . . . . . . . . . . . . . . . . . . . 182
15 Regularization 183
15.1 KL Divergence in RL Optimization . . . . . . . . . . . . . . . . . . . . . . . . 183
15.1.1 Reference Model to Generations . . . . . . . . . . . . . . . . . . . . . 184
15.1.2 Implementation Example . . . . . . . . . . . . . . . . . . . . . . . . . 184
15.2 Other Tools to Control Optimization . . . . . . . . . . . . . . . . . . . . . . . 185
15.2.1 Pretraining Gradients in RL . . . . . . . . . . . . . . . . . . . . . . . . 185
15.2.2 Next-token Accuracy in DPO . . . . . . . . . . . . . . . . . . . . . . . 185
15.2.3 Margin-Based Regularization in Reward Modeling . . . . . . . . . . . 186
15.3 Implicit Regularization . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 186
15.3.1 SFT Memorizes, RL Generalizes . . . . . . . . . . . . . . . . . . . . . 187
15.3.2 Retaining by Doing: On-Policy Data Mitigates Forgetting . . . . . . . 187
15.3.3 RL’s Razor: Why Online RL Forgets Less . . . . . . . . . . . . . . . . 190
16 Evaluation 193
16.1 Prompting Formatting . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 194
16.1.1 Few-Shot Prompting and Log-Likelihood Scoring . . . . . . . . . . . . 194
16.1.2 Chain-of-Thought Prompting . . . . . . . . . . . . . . . . . . . . . . . 196
16.1.3 Zero-Shot Instruction Following . . . . . . . . . . . . . . . . . . . . . . 196
16.1.4 Reasoning-Era Evaluation Prompts . . . . . . . . . . . . . . . . . . . . 197
16.1.5 The Complexity of Agentic Evaluations . . . . . . . . . . . . . . . . . 197
16.2 Why Many External Evaluation Comparisons Are Unreliable . . . . . . . . . 198
16.3 How Labs Actually Use Evaluations Internally to Improve Models . . . . . . 199
16.4 Contamination . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 201
16.5 Tooling . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 202
17 Crafting Model Character and Products 203
17.1 Character Training . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 203
17.1.1 Persona Vectors . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 205
17.1.2 The Assistant Axis . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 208
17.1.3 Persona Subnetworks . . . . . . . . . . . . . . . . . . . . . . . . . . . . 211
17.2 Model Specifications . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 212
17.3 Product Cycles and What’s Next for RLHF . . . . . . . . . . . . . . . . . . . 213
