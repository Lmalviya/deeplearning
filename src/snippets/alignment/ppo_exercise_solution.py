import numpy as np

def ppo_clip_loss(logp_new, logp_old, adv, eps=0.2):
    ratio = np.exp(logp_new - logp_old)                       # compute in log space, then exponentiate
    unclipped = ratio * adv
    clipped = np.clip(ratio, 1 - eps, 1 + eps) * adv
    return -np.mean(np.minimum(unclipped, clipped))           # pessimistic bound; minus = minimize

def gae(rewards, values, gamma=1.0, lam=0.95):
    T = len(rewards)
    deltas = rewards + gamma * values[1:] - values[:-1]       # TD residuals
    adv, running = np.zeros(T), 0.0
    for t in reversed(range(T)):
        running = deltas[t] + gamma * lam * running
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
