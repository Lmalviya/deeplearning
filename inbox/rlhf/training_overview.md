# Reading Notes: RL Problem Formulation (the foundation of RLHF)

> **The one question this whole section answers:**
> *How do we describe, in math, an agent that is trying to do well?*
>
> We build the answer one piece at a time. Each step adds one new idea on top of the previous one.

---

## Step 1: Start with a simple loop

Picture an agent (for example, a chatbot) working inside an environment. Every moment, the same loop repeats:

```
   ┌──────────────────────────────────────────────┐
   │                                              │
   ▼                                              │
 State s_t ──► Agent chooses action a_t ──► Reward r(s_t, a_t)
                                                  │
                                                  ▼
                                        Environment moves to s_{t+1}
```

- **State $s_t$**: what the situation looks like at time $t$
- **Action $a_t$**: what the agent does
- **Reward $r(s_t, a_t)$**: a score for that action in that situation

The agent wants **high reward**. That raises the next question: *how does the agent decide what to do?*

---

## Step 2: The agent's decision-maker is the **policy**

The thing that picks actions is the **policy**, written:

$$\pi(a_t \mid s_t)$$

Read it as *"the probability of taking action $a_t$ when in state $s_t$."*

A policy doesn't output one fixed answer. It outputs a **probability for every possible action**, and the agent **samples** from it. For example, given the state "user asked for help":

| Action | Probability |
|---|---|
| Helpful answer | 0.70 |
| Clarifying question | 0.25 |
| Rude answer | 0.05 |

When a **neural network** plays the role of $\pi$, we call it **deep RL**. RLHF grew out of deep RL.

🔗 **Link to RLHF:** the policy is the **LLM**. The state is the prompt plus the text so far, and the action is the next token.

The policy only controls the agent's half of the story. After the agent acts, the **world** responds. *How does the world respond?*

---

## Step 3: The environment has its own rules (**dynamics**)

Two things belong to the environment, not the agent:

1. **Where things start**, the initial state distribution:
   $$\rho_0(s_0)$$
   *"How likely is each starting situation?"* (e.g., which prompt the model receives)

2. **How things change**, the transition dynamics:
   $$p(s_{t+1} \mid s_t, a_t)$$
   *"Given where we are and what the agent did, what situation comes next?"*

So there are **two players**, and both involve chance:

| Who | Controls | Symbol |
|---|---|---|
| Agent | Which action to take | $\pi(a_t \mid s_t)$ |
| Environment | How it starts and what happens next | $\rho_0(s_0)$, $p(s_{t+1} \mid s_t, a_t)$ |

When these two keep taking turns, they produce a whole **sequence** of events. That sequence has a name.

---

## Step 4: One full run is a **trajectory** $\tau$

$$\tau = (s_0,\ a_0,\ s_1,\ a_1,\ s_2,\ \dots,\ s_T)$$

A trajectory is the complete story of one episode, from start to end.

Since both players involve chance, every run can come out differently. So we ask: **how likely is one particular trajectory?**

We multiply the probability of every event that had to happen, in order:

$$
p_\pi(\tau) \;=\; \underbrace{\rho_0(s_0)}_{\text{this start}}
\;\prod_{t=0}^{T-1}
\underbrace{\pi(a_t \mid s_t)}_{\text{agent picked this}}
\cdot
\underbrace{p(s_{t+1} \mid s_t, a_t)}_{\text{world responded this way}}
$$

($\prod$ means "multiply all of these together.")

**Small example (2 steps):**

| Event | Probability |
|---|---|
| Start in $s_0$ | 0.5 |
| Agent picks $a_0$ | 0.8 |
| World goes to $s_1$ | 0.9 |
| Agent picks $a_1$ | 0.6 |
| World goes to $s_2$ | 1.0 |

$$p_\pi(\tau) = 0.5 \times 0.8 \times 0.9 \times 0.6 \times 1.0 = 0.216$$

**Key point:** changing the policy $\pi$ changes how likely each trajectory is. A good policy makes **high-reward trajectories more likely**. That's the lever the agent has.

So far we know how likely each trajectory is. Next we need to know **how good** a trajectory is.

---

## Step 5: Scoring a trajectory, with **discounting**

The obvious score for a trajectory is the sum of its rewards. RL usually adds one tweak, a **discount factor** $\gamma$ (between 0 and 1):

$$\text{Return}(\tau) = \sum_{t=0}^{T-1} \gamma^t \, r(s_t, a_t) = r_0 + \gamma r_1 + \gamma^2 r_2 + \dots$$

Each step further into the future, the reward gets multiplied by $\gamma$ once more, so it counts **a bit less**.

**Example:** rewards are 1, 1, 1 and $\gamma = 0.9$

$$1 + 0.9 + 0.81 = 2.71 \quad (\text{instead of } 3)$$

**What γ controls:**

| γ | Agent behavior |
|---|---|
| Near 0 | Impatient: only cares about the reward right now |
| Near 1 | Patient: future rewards matter almost as much |

Now we can score **one** trajectory. But the policy is random, so it produces **many different** trajectories. *How do we score the policy itself?*

---

## Step 6: Scoring a policy means **averaging** over its trajectories

We take the **expected value** (the average) of the return across all trajectories the policy might produce, weighted by how likely each one is (from Step 4):

$$
J(\pi) \;=\; \mathbb{E}_{\tau \sim p_\pi}\left[\sum_{t=0}^{T-1} \gamma^t \, r(s_t, a_t)\right]
$$

Read it piece by piece:

- $\tau \sim p_\pi$: trajectories are drawn using the probabilities from **Step 4**
- $\sum \gamma^t r$: each trajectory is scored using the return from **Step 5**
- $\mathbb{E}[\cdot]$: average those scores

$J(\pi)$ is called the **expected return** of the policy. It is **one number** that tells you how good the policy is.

---

## Step 7: The goal is to **find the best policy**

Now the whole RL problem fits in one line:

$$
\boxed{\;\max_{\pi}\; J(\pi) \;=\; \max_{\pi}\; \mathbb{E}_{\tau \sim p_\pi}\left[\sum_{t=0}^{T-1} \gamma^t \, r(s_t, a_t)\right]\;}
$$

> **Find the policy whose trajectories earn the highest average discounted reward.**

The best achievable value is written:

$$J^* = \max_\pi J(\pi)$$

The policy that achieves it is the **optimal policy**.

---

## Step 8: What if the task never ends?

So far the episode stopped after $T$ steps (a **finite horizon**). Some tasks **keep going forever** (continuing tasks), so $T \to \infty$.

That creates a problem: adding rewards forever could total **infinity**, and then every policy looks equally "infinitely good". You can't compare them.

**Fix:** use $\gamma < 1$. Each future reward is multiplied by a smaller and smaller number ($\gamma, \gamma^2, \gamma^3, \dots \to 0$), so the infinite sum settles to a **finite** value.

For example, with reward 1 every step and $\gamma = 0.9$:

$$1 + 0.9 + 0.81 + \dots = \frac{1}{1 - 0.9} = 10$$

So discounting has **two jobs**:
1. Express a preference for sooner rewards (Step 5)
2. Keep the objective mathematically well-defined for endless tasks (this step)

---

## 🧵 The whole chain in one view

```
Policy π(a|s)                      ← the agent's choices        (Step 2)
     +
Dynamics ρ₀(s₀), p(s'|s,a)         ← the world's responses      (Step 3)
     │
     ▼
Probability of each trajectory p_π(τ)                          (Step 4)
     │
     ▼
Score each trajectory: Σ γᵗ r(sₜ, aₜ)                          (Step 5)
     │
     ▼
Average over trajectories → J(π)                               (Step 6)
     │
     ▼
Find the π that maximizes J(π) → J*                            (Step 7)
```

**In one sentence:** the policy and the environment together decide which trajectories happen, rewards decide how good each trajectory is, and RL searches for the policy that makes good trajectories most likely.

🔗 **Why this matters for RLHF:** in RLHF, the policy is the LLM, and the reward comes from a **reward model trained on human preferences**. Everything above stays the same. "Good" just means "what humans prefer."




----
# 1. A Simple Example: The Thermostat

Consider a thermostat whose goal is to maintain a room temperature of **70°F**. In Reinforcement Learning (RL), the agent initially has no knowledge of the task and learns a good policy through trial and error.

The thermostat example contains five key components:

| Component | Meaning |
|---|---|
| **State (s_t)** | Current room temperature, e.g., 65°F. |
| **Action (a_t)** | Turn the heater ON or OFF. |
| **Reward (r_t)** | +1 if temperature is within 2°F of the target; otherwise 0. |
| **Policy (π)** | A rule that selects an action based on the current state. |
| **Transition** | The room warms when the heater is ON and cools when it is OFF. |

**Example policy:**

\[
\pi(a_t=\text{ON}\mid s_t)=
\begin{cases}
1 & \text{if } s_t < 70°F\\
0 & \text{otherwise}
\end{cases}
\]

This policy turns the heater ON below 70°F and OFF otherwise. It is a possible learned policy, but not necessarily optimal.

**Important distinction:** The agent controls the environment through its actions, but cannot control the underlying physical dynamics, such as how quickly the room heats or cools.

---

# 2. How RLHF Modifies the Standard RL Setup

RLHF modifies classical RL in three important ways:

## 2.1 Replace the Reward Function with a Reward Model

- **Standard RL:** The reward is part of the environment and is generally fixed.
- **RLHF:** A learned reward model \(r_\theta(s_t,a_t)\), trained using human preferences, estimates how desirable a response is.

**Why?** Human preferences are difficult to express through manually defined reward functions. A learned reward model provides greater flexibility and control over the desired model behavior, but introduces additional implementation complexity.

## 2.2 No State Transitions Between Prompts

In standard RLHF:

- **Initial state:** A prompt sampled from the training dataset.
- **Action:** The language model's generated completion.
- **Episode/Rollout:** One complete prompt-completion pair.

Unlike classical RL, where actions influence subsequent states and create a sequence of state-action transitions, the generated completion does not determine the next prompt.

Therefore, each prompt-completion pair is treated as an independent episode.

## 2.3 Response-Level Rewards and No Discounting

- **Standard RL:** Rewards can be assigned at individual time steps. A discount factor \(\gamma < 1\) balances immediate and future rewards across sequential decisions.
- **RLHF:** The reward is generally assigned to the entire generated response rather than individual tokens.

A response contains multiple generated tokens, but they are treated collectively as one action for reward attribution.

To ensure every token contributes to the same response-level objective, RLHF implementations typically use:

\[
\boxed{\gamma=1}
\]

This means **no discounting**: rewards are not reduced based on how far into the sequence they occur.

This simplified RL setup is sometimes referred to as a **bandit problem**.

---

# 3. Key Differences: Standard RL vs RLHF

| Aspect | Standard RL | RLHF |
|---|---|---|
| Reward | Environment-defined reward | Learned reward model |
| State | Environment state | Input prompt |
| Action | Agent's action | Generated completion |
| Episode | Multiple state-action transitions | One prompt-completion pair |
| Reward assignment | Can be per time step | Typically response-level |
| Discount factor | Usually \(\gamma < 1\) | Typically \(\gamma = 1\) |

**Mental model:** RLHF simplifies the traditional sequential RL problem. The LLM receives a prompt, generates a response, and receives a preference-based reward for the overall response rather than navigating through multiple environment states.

## Key Differences: Standard RL vs RLHF for Language Models

| Aspect | Standard RL | RLHF (Language Models) |
|---|---|---|
| **Policy** | Learned from scratch (random initialization). | Fine-tuned from a pretrained language model. |
| **Reward signal** | Environment reward function \(r(s_t,a_t)\). | Learned reward/preference model \(r_\theta(x,y)\), where \(x\) = prompt and \(y\) = completion. |
| **State transition** | Yes: environment dynamics \(p(s_{t+1}\mid s_t,a_t)\). | Typically no: prompts are sampled from a dataset, and the completion does not define the next prompt. |
| **Action** | A single environment action \(a_t\). | A completion \(y\), consisting of a sequence of tokens sampled from \(\pi_\theta(\cdot\mid x)\). |
| **Reward granularity** | Often per-step or fine-grained. | Usually response-level (bandit-style), with no discounting (\(\gamma=1\)). |

Horizon Multi-step episode (T > 1) Often single-step (T = 1),
though multi-turn can be
modeled as longer-horizon

Given the single-turn nature of the problem, the optimization can be re-written without the
time horizon and discount factor (and with an explicit reward model):
max
π
Eτ∼π [rθ(st, at)] .

## Fine-Tuning and Regularization
This strong prior for RLHF induces a need to prevent the optimization from drifting too
far from the initial policy. In order to succeed in a fine-tuning regime, RLHF techniques
employ multiple types of regularization to control the optimization.
 The goal is to allow the
reward maximization to still occur without the model succumbing to over-optimization,

 The most common change to the optimization function is to add a
KL divergence penalty on the distance between the current RLHF policy and the starting
point of the optimization. The β hyperparameter set when training the model controls the
strength of this constraint – a larger β keeps the model closer to its starting point, while a
smaller β gives the optimizer more freedom to chase reward:

\max_{\pi} \mathbb{E}_{\tau \sim \pi} \left[ r_{\theta}(s_t, a_t) \right] - \beta D_{\mathrm{KL}}\left( \pi(\cdot \mid s_t) \,\|\, \pi_{\mathrm{ref}}(\cdot \mid s_t) \right)

## Optimization Tools
Reward modeling (Chapter 5): A model is trained to capture the signal from
collected preference data and can then output a scalar reward indicating the quality of
future text.
• Instruction fine-tuning (Chapter 4): A prerequisite to RLHF where models are
taught the question-answer format used in the majority of language modeling interac￾tions today by imitating preselected examples.
• Rejection sampling (Chapter 9): The most basic RLHF technique where candidate
completions for instruction fine-tuning are filtered by a reward model imitating human
preferences.
• Policy gradients (Chapter 6): The reinforcement learning algorithms used in the
seminal examples of RLHF to update parameters of a language model with respect to
the signal from a reward model.
• Direct alignment algorithms (Chapter 8): Algorithms that directly optimize a
policy from pairwise preference data, rather than learning an intermediate reward
model to then optimize later.

Transition to MOPD and Agents
 A key product-market-fit for reasoning models was the evolution into coding agents, which
was accompanied by another change in canonical post-training recipes. There were two key
changes. First, another new training method, multi-teacher on-policy distillation (MOPD,
covered in Chapter 12), became a popular tool for merging multiple, diverse skills into a final
model. Second is simpler, as post-training compute continued to scale rapidly, especially in
reinforcement learning phases.
Xiaomi’s MiMo-V2-Flash was the first technical report to document the modern MOPD
process [63], and the team later wrote a standalone paper on the topic [64]. The technical
report summarizes this form of post-training recipe in a simple form, shown in fig. 12: general
SFT is followed by domain-specialized teacher training (more SFT and extensive RL), then
uses multi-teacher on-policy distillation (MOPD) to merge them into a final model. Other
models use this form of recipe, such as NVIDIA’s Nemotron 3 Ultra [65], which is largely
similar but with two consecutive MOPD phases across experts. Overall, these recipes have

less complexity in the form of iterative model versions (a depth) of the recipe, but more
complexity in needing to specialize many crucial experts (a form of breadth). Note that
previous generations of post-training still handled a wide breadth of tasks, but it was less
segmented in the training process, i.e. most tasks were trained in the same training stages.
[image: C:\Users\23add\workspace\learning\inbox\rlhf\image_2.png]