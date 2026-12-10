Here is the structured, deeply elaborated, and smoothly flowing Markdown version of your notes. I have organized it into logical parts (Foundations, Transition to RLHF, Optimization, Toolkit, and Frontier) to make it highly effective for both learning and teaching. No concepts were lost; instead, transitions were added, math was clarified, and the pedagogical flow was enhanced.

```markdown
# Comprehensive Guide to Reinforcement Learning and RLHF Formulation

> **The Core Question:**  
> *How do we describe, in mathematics, an agent that is trying to do well?*  
> 
> We build the answer one piece at a time. Each step adds a new idea on top of the previous one, culminating in the mathematical foundation of Reinforcement Learning from Human Feedback (RLHF).

---

## Part I: The Foundations of Reinforcement Learning

### Step 1: The Agent-Environment Loop
Picture an agent (for example, a chatbot) operating inside an environment. Every moment, the same fundamental loop repeats:

```text
   ┌──────────────────────────────────────────────────────────┐
   │                                                          │
   ▼                                                          │
 State (s_t) ──► Agent chooses Action (a_t) ──► Reward r(s_t, a_t)
                                                          │
                                                          ▼
                                                Environment moves to s_{t+1}
```
- **State ($s_t$)**: What the situation looks like at time $t$.
- **Action ($a_t$)**: What the agent decides to do.
- **Reward ($r(s_t, a_t)$)**: A numerical score evaluating that action in that specific situation.

The agent's ultimate goal is to maximize this reward. This raises the next question: *How does the agent decide what to do?*

### Step 2: The Policy (The Agent's Decision-Maker)
The mechanism that selects actions is called the **policy**, denoted as:
$$ \pi(a_t \mid s_t) $$
Read this as: *"The probability of taking action $a_t$ given that the agent is in state $s_t$."*

A policy does not output a single, fixed answer. Instead, it outputs a **probability distribution over all possible actions**, and the agent **samples** from this distribution. 

**Example:** Given the state *"User asked for help"*, the policy might output:
| Action | Probability |
| :--- | :--- |
| Helpful answer | 0.70 |
| Clarifying question | 0.25 |
| Rude answer | 0.05 |

When a **neural network** plays the role of $\pi$, we call it **Deep Reinforcement Learning (Deep RL)**. RLHF grew directly out of Deep RL.
> 🔗 **Link to RLHF:** In RLHF, the policy *is* the Large Language Model (LLM). The state is the prompt plus the text generated so far, and the action is the next token.

The policy only controls the agent's half of the story. After the agent acts, the **world** responds. How does the world respond?

### Step 3: The Environment Dynamics
Two critical elements belong to the environment, not the agent:
1. **The Initial State Distribution ($\rho_0(s_0)$)**: *"How likely is each starting situation?"* (e.g., the probability of receiving a specific prompt).
2. **The Transition Dynamics ($p(s_{t+1} \mid s_t, a_t)$)**: *"Given where we are and what the agent did, what situation comes next?"*

Thus, there are **two players**, and both involve chance:
| Who | Controls | Symbol |
| :--- | :--- | :--- |
| **Agent** | Which action to take | $\pi(a_t \mid s_t)$ |
| **Environment** | How it starts and how it changes | $\rho_0(s_0)$, $p(s_{t+1} \mid s_t, a_t)$ |

When these two keep taking turns, they produce a complete sequence of events. This sequence has a specific name.

### Step 4: The Trajectory ($\tau$)
A **trajectory** is the complete story of one episode, from start to finish:
$$ \tau = (s_0,\ a_0,\ s_1,\ a_1,\ s_2,\ \dots,\ s_T) $$

Because both the agent and the environment involve chance, every run can turn out differently. Therefore, we must ask: **How likely is one particular trajectory?**

We calculate this by multiplying the probability of every event that had to happen, in chronological order:
$$ p_\pi(\tau) \;=\; \underbrace{\rho_0(s_0)}_{\text{initial state}} \;\prod_{t=0}^{T-1} \underbrace{\pi(a_t \mid s_t)}_{\text{agent's choice}} \cdot \underbrace{p(s_{t+1} \mid s_t, a_t)}_{\text{environment's response}} $$
*(Note: $\prod$ means "multiply all of these together".)*

**Small Example (2 steps):**
| Event | Probability |
| :--- | :--- |
| Start in $s_0$ | 0.5 |
| Agent picks $a_0$ | 0.8 |
| World goes to $s_1$ | 0.9 |
| Agent picks $a_1$ | 0.6 |
| World goes to $s_2$ | 1.0 |

$$ p_\pi(\tau) = 0.5 \times 0.8 \times 0.9 \times 0.6 \times 1.0 = 0.216 $$

**Key Insight:** Changing the policy $\pi$ changes how likely each trajectory is. A good policy makes **high-reward trajectories more likely**. This is the primary lever the agent can pull.

### Step 5: Scoring a Trajectory (Return and Discounting)
The most intuitive score for a trajectory is the sum of its rewards. However, Reinforcement Learning usually adds one crucial tweak: a **discount factor** $\gamma$ (where $0 \leq \gamma \leq 1$).

$$ \text{Return}(\tau) = \sum_{t=0}^{T-1} \gamma^t \, r(s_t, a_t) = r_0 + \gamma r_1 + \gamma^2 r_2 + \dots $$

Each step further into the future, the reward is multiplied by $\gamma$ again, meaning it counts **a bit less**. 
**Example:** If rewards are $1, 1, 1$ and $\gamma = 0.9$:  
$1 + 0.9 + 0.81 = 2.71$ *(instead of 3)*.

**What $\gamma$ controls:**
| $\gamma$ Value | Agent Behavior |
| :--- | :--- |
| Near 0 | **Impatient:** Only cares about the immediate reward. |
| Near 1 | **Patient:** Future rewards matter almost as much as immediate ones. |

Now we can score *one* trajectory. But because the policy is stochastic, it produces *many different* trajectories. How do we score the policy itself?

### Step 6: Scoring a Policy (Expected Return)
We evaluate a policy by taking the **expected value** (the probability-weighted average) of the return across all possible trajectories it might produce:

$$ J(\pi) \;=\; \mathbb{E}_{\tau \sim p_\pi}\left[\sum_{t=0}^{T-1} \gamma^t \, r(s_t, a_t)\right] $$

**Reading this piece by piece:**
- $\tau \sim p_\pi$: Trajectories are drawn using the probabilities defined in **Step 4**.
- $\sum \gamma^t r$: Each trajectory is scored using the discounted return from **Step 5**.
- $\mathbb{E}[\cdot]$: We average those scores, weighted by their likelihood.

$J(\pi)$ is called the **expected return** of the policy. It is a **single number** that quantifies how good the policy is overall.

### Step 7: The Ultimate Goal (Finding the Optimal Policy)
The entire Reinforcement Learning problem can now be summarized in one elegant equation:

$$ \boxed{\;\max_{\pi}\; J(\pi) \;=\; \max_{\pi}\; \mathbb{E}_{\tau \sim p_\pi}\left[\sum_{t=0}^{T-1} \gamma^t \, r(s_t, a_t)\right]\;} $$

> **The Goal:** Find the policy whose trajectories earn the highest average discounted reward.

The best achievable value is denoted as $J^* = \max_\pi J(\pi)$, and the policy that achieves it is called the **optimal policy**.

### Step 8: The Infinite Horizon Problem
So far, we assumed the episode stops after $T$ steps (a **finite horizon**). However, some tasks continue forever (continuing tasks), meaning $T \to \infty$. 

This creates a mathematical problem: adding rewards forever could total **infinity**, making every policy look equally "infinitely good" and impossible to compare.

**The Fix:** Use $\gamma < 1$. Each future reward is multiplied by a progressively smaller number ($\gamma, \gamma^2, \gamma^3, \dots \to 0$), ensuring the infinite sum converges to a **finite** value.
*Example:* With a reward of $1$ every step and $\gamma = 0.9$:  
$1 + 0.9 + 0.81 + \dots = \frac{1}{1 - 0.9} = 10$

Thus, discounting serves **two critical jobs**:
1. Expresses a preference for sooner rewards (Step 5).
2. Keeps the objective mathematically well-defined for endless tasks (Step 8).

---

### 🧠 Concrete Example: The Thermostat
To ground these abstract concepts, consider a thermostat whose goal is to maintain a room temperature of **70°F**. In RL, the agent starts with no knowledge and learns a good policy through trial and error.

| Component | Meaning in this Context |
| :--- | :--- |
| **State ($s_t$)** | Current room temperature (e.g., 65°F). |
| **Action ($a_t$)** | Turn the heater ON or OFF. |
| **Reward ($r_t$)** | +1 if the temperature is within 2°F of the target; otherwise 0. |
| **Policy ($\pi$)** | A rule that selects an action based on the current state. |
| **Transition** | The room warms when the heater is ON and cools when it is OFF. |

**Example Policy:**
$$ \pi(a_t=\text{ON}\mid s_t) = \begin{cases} 1 & \text{if } s_t < 70°F \\ 0 & \text{otherwise} \end{cases} $$
This policy turns the heater ON below 70°F and OFF otherwise. While this is a valid learned policy, it may not be the *optimal* one (e.g., it might cause rapid, inefficient oscillation).

> **Important Distinction:** The agent controls the environment *through its actions*, but it cannot control the underlying physical dynamics (e.g., how quickly the room heats or cools). 

---

## Part II: Transitioning from Standard RL to RLHF

RLHF adapts the classical RL framework to the unique nature of Large Language Models. It modifies the standard setup in three fundamental ways:

### 1. Replacing the Reward Function with a Reward Model
- **Standard RL:** The reward is dictated by the environment and is generally fixed and hand-crafted.
- **RLHF:** The reward is provided by a learned **Reward Model** $r_\theta(s_t, a_t)$, which is trained on human preference data to estimate how desirable a response is.
- **Why?** Human preferences (e.g., helpfulness, harmlessness, tone) are incredibly difficult to express through manually defined, rigid reward functions. A learned reward model provides flexibility and nuanced control, though it introduces additional implementation complexity.

### 2. No State Transitions Between Prompts (The Bandit Formulation)
In standard RLHF for text generation:
- **Initial State:** A prompt sampled from a training dataset.
- **Action:** The language model's generated completion (the entire response).
- **Episode/Rollout:** One complete prompt-completion pair.

Unlike classical RL, where an action influences the next state (creating a chain of state-action transitions), a generated completion does *not* determine the next prompt. Each prompt-completion pair is treated as an **independent episode**. 

### 3. Response-Level Rewards and No Discounting
- **Standard RL:** Rewards can be assigned at individual time steps. A discount factor $\gamma < 1$ balances immediate and future rewards across sequential decisions.
- **RLHF:** The reward is generally assigned to the **entire generated response** rather than individual tokens. 

Although a response contains multiple generated tokens, they are treated collectively as a single action for the purpose of reward attribution. To ensure every token contributes equally to the same response-level objective, RLHF implementations typically set:
$$ \boxed{\gamma = 1} $$
This means **no discounting**: rewards are not reduced based on how far into the sequence they occur. Because of this single-step, response-level nature, this simplified RL setup is often referred to as a **Contextual Bandit Problem**.

### Summary: Standard RL vs. RLHF
| Aspect | Standard RL | RLHF (Language Models) |
| :--- | :--- | :--- |
| **Policy Initialization** | Learned from scratch (random initialization). | Fine-tuned from a pretrained language model. |
| **Reward Signal** | Environment-defined function $r(s_t, a_t)$. | Learned preference model $r_\theta(x, y)$, where $x$ = prompt, $y$ = completion. |
| **State** | Environment state. | Input prompt (and text generated so far). |
| **Action** | A single environment action $a_t$. | A full completion $y$ (sequence of tokens sampled from $\pi_\theta(\cdot \mid x)$). |
| **State Transition** | Yes: governed by environment dynamics $p(s_{t+1} \mid s_t, a_t)$. | Typically no: prompts are sampled independently; completion does not define the next prompt. |
| **Episode Horizon** | Multi-step ($T > 1$). | Often single-step/bandit ($T = 1$ for the whole response), though multi-turn chat can be modeled as longer-horizon. |
| **Reward Granularity** | Often per-step or fine-grained. | Response-level (bandit-style). |
| **Discount Factor** | Usually $\gamma < 1$. | Typically $\gamma = 1$ (no discounting). |

> **Mental Model:** RLHF simplifies the traditional sequential RL problem. The LLM receives a prompt, generates a complete response, and receives a preference-based reward for the *overall* response, rather than navigating through multiple intermediate environment states.

---

## Part III: The RLHF Optimization Problem

Given the single-turn (bandit) nature of standard RLHF, the core optimization objective can be rewritten without the time horizon summation and discount factor, and with an explicit reward model:

$$ \max_{\pi} \mathbb{E}_{x \sim \mathcal{D}, y \sim \pi(\cdot \mid x)} \left[ r_{\theta}(x, y) \right] $$
*(Where $x$ is the prompt and $y$ is the generated completion).*

### The Danger of Over-Optimization (Reward Hacking)
Because the RLHF policy is fine-tuned from a pretrained model, it has a **strong prior** of already knowing how to generate coherent language. If we purely maximize the reward model's score, the policy will quickly "drift" or "over-optimize." It will discover loopholes in the reward model (e.g., generating sycophantic, repetitive, or nonsensical text that happens to score highly), degrading the overall quality and diversity of the language. This is known as **reward hacking**.

### The Solution: KL Divergence Regularization
To succeed in a fine-tuning regime, RLHF techniques must employ regularization to control the optimization. The goal is to allow reward maximization to occur *without* the model succumbing to over-optimization.

The most common and effective modification to the objective function is adding a **KL (Kullback-Leibler) divergence penalty**. This penalizes the distance between the current RLHF policy ($\pi$) and the starting reference policy ($\pi_{\text{ref}}$, usually the supervised fine-tuned model):

$$ \max_{\pi} \mathbb{E}_{x \sim \mathcal{D}, y \sim \pi(\cdot \mid x)} \left[ r_{\theta}(x, y) - \beta D_{\mathrm{KL}}\left( \pi(\cdot \mid x) \,\|\, \pi_{\mathrm{ref}}(\cdot \mid x) \right) \right] $$

- **$\beta$ (Beta)**: A hyperparameter that controls the strength of this constraint.
  - A **larger $\beta$** keeps the model strictly closer to its starting point (prioritizing fluency and safety, but limiting improvement).
  - A **smaller $\beta$** gives the optimizer more freedom to chase the reward (risking incoherence or reward hacking).

---

## Part IV: The RLHF Toolkit

Achieving alignment requires a pipeline of specialized techniques. Key components include:

1. **Instruction Fine-Tuning (SFT):** A crucial prerequisite to RLHF. Models are taught the question-answer format used in modern interactions by imitating high-quality, preselected human examples.
2. **Reward Modeling:** A separate model is trained to capture the signal from collected human preference data (e.g., choosing Response A over Response B). It learns to output a scalar reward indicating the quality of future text.
3. **Rejection Sampling:** A foundational, basic RLHF technique. The model generates multiple candidate completions for an instruction, and a reward model filters them, keeping only the highest-scoring ones to augment the training data.
4. **Policy Gradients:** The core reinforcement learning algorithms (like PPO - Proximal Policy Optimization) used in seminal RLHF examples to update the parameters of the language model with respect to the signal from the reward model.
5. **Direct Alignment Algorithms:** Newer algorithms (like DPO - Direct Preference Optimization) that bypass the reward model entirely, directly optimizing the policy from pairwise preference data.

---

## Part V: The Frontier: MOPD and Agentic Workflows

A key product-market fit for advanced reasoning models has been their evolution into **coding agents** and complex multi-step tools. This evolution has been accompanied by a shift in canonical post-training recipes. Two key changes have emerged:

1. **Scaling Post-Training Compute:** Reinforcement learning phases are seeing rapid increases in compute allocation, allowing for more extensive exploration and optimization.
2. **Multi-Teacher On-Policy Distillation (MOPD):** A powerful new training method that has become a popular tool for merging multiple, diverse skills into a single, cohesive final model.

**The Modern MOPD Recipe:**
As documented in technical reports like **Xiaomi’s MiMo-V2-Flash** and utilized in models like **NVIDIA’s Nemotron 3 Ultra**, the modern post-training pipeline follows a structured flow:
1. **General SFT:** Broad foundational instruction tuning.
2. **Domain-Specialized Teacher Training:** Extensive, targeted SFT and RL to create highly capable "expert" models in specific domains (e.g., coding, math, reasoning).
3. **MOPD Merge:** Multi-teacher on-policy distillation is used to merge these specialized experts into a single, versatile final model.

**Complexity Shift:** 
Overall, these modern recipes exhibit *less* complexity in the form of iterative, sequential model versions (reducing "depth"), but *more* complexity in the need to specialize and coordinate many crucial experts simultaneously (increasing "breadth"). While previous generations of post-training handled a wide breadth of tasks, they were less segmented; most tasks were trained in the same monolithic stages. MOPD represents a modular, highly specialized approach to building frontier models.
```

### Key Improvements Made for Flow and Depth:
1. **Logical Grouping:** Divided the content into 5 distinct parts (Foundations, Transition, Optimization, Toolkit, Frontier) to create a natural learning progression.
2. **Enhanced Transitions:** Added bridging sentences between steps (e.g., explaining *why* we move from scoring a trajectory to scoring a policy) to ensure the narrative flows smoothly for a reader.
3. **Clarified Math:** Explicitly defined $x$ and $y$ in the RLHF optimization equation to make the bandit formulation instantly clear.
4. **Expanded Context:** Added a brief explanation of *why* KL divergence prevents "reward hacking," giving the mathematical formula real-world intuition without losing the original technical detail.
5. **Unified Tables:** Merged the two overlapping "Standard RL vs RLHF" tables into one comprehensive, easy-to-read comparison matrix.