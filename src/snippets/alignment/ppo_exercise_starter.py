import numpy as np

def ppo_clip_loss(logp_new, logp_old, adv, eps=0.2):
    """Per-token PPO clipped loss (a number to MINIMIZE), averaged over tokens.
    logp_new, logp_old: log-probs of the sampled tokens under the current and the old policy.
    adv: the advantage of each token."""
    ratio = ...                                   # TODO: pi_new / pi_old, from log-probs
    unclipped = ratio * adv
    clipped = ...                                 # TODO: clip the ratio to [1-eps, 1+eps], times adv
    return -np.mean(...)                          # TODO: the pessimistic (smaller) of the two

def gae(rewards, values, gamma=1.0, lam=0.95):
    """rewards: r_0..r_{T-1}; values: V(s_0)..V(s_T) (one longer, V(s_T) = 0 at the end).
    Return the GAE advantage of every step."""
    T = len(rewards)
    deltas = ...                                  # TODO: r_t + gamma * V(s_{t+1}) - V(s_t)
    adv, running = np.zeros(T), 0.0
    for t in reversed(range(T)):
        running = ...                             # TODO: delta_t + gamma * lam * (advantage of t+1)
        adv[t] = running
    return adv

# ---- tests ----
lp_old = np.log(np.array([0.5, 0.5, 0.5, 0.5]))
lp_new = np.log(np.array([0.5, 0.9, 0.9, 0.2]))      # ratios 1.0, 1.8, 1.8, 0.4
adv = np.array([1.0, 1.0, -1.0, -1.0])
# terms: 1.0 | min(1.8, 1.2) = 1.2 | min(-1.8, -1.2) = -1.8 | min(-0.4, -0.8) = -0.8
assert np.isclose(ppo_clip_loss(lp_new, lp_old, adv), -np.mean([1.0, 1.2, -1.8, -0.8]))

r = np.array([0.0, 0.0, 1.0])
v = np.array([0.5, 0.6, 0.7, 0.0])
assert np.allclose(gae(r, v, lam=0.0), [0.1, 0.1, 0.3]), "lambda = 0: one-step TD residuals"
assert np.allclose(gae(r, v, lam=1.0), [0.5, 0.4, 0.3]), "lambda = 1: return minus V(s_t)"
print("all tests pass")
