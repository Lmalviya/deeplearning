# Reusing each batch for 16 gradient steps: importance-sampled policy gradient without and with
# PPO's clip, over a training run of 60 batches. A 20-action bandit stands in for "which
# completion to write": each action has a true mean reward, observed with noise (std 2).
import numpy as np

K, BATCH, LR, EPS, EPOCHS, ITERS = 20, 32, 0.5, 0.2, 16, 60
softmax = lambda z: np.exp(z - z.max()) / np.exp(z - z.max()).sum()
entropy = lambda p: -(p * np.log(p + 1e-12)).sum()

def update(z_old, a, adv, clip):
    p_old, z = softmax(z_old), z_old.copy()
    for _ in range(EPOCHS):                         # several gradient steps on the SAME samples
        p = softmax(z)
        ratio = p[a] / p_old[a]                     # importance ratio pi_new / pi_old
        active = np.ones(len(a), bool)
        if clip:                                    # PPO: drop the term once its ratio left [1-eps, 1+eps]
            active = ~(((adv > 0) & (ratio > 1 + EPS)) | ((adv < 0) & (ratio < 1 - EPS)))
        w = adv * ratio * active                    # gradient of mean(ratio * adv) over active terms:
        g = np.bincount(a, weights=w, minlength=K) - w.sum() * p   # sum_i w_i (onehot(a_i) - p)
        z += LR * g / len(a)
    p = softmax(z)
    return z, (p_old * np.log(p_old / p)).sum()     # new logits, KL(old || new) of this update

def train(clip, seed):
    rng = np.random.default_rng(seed)
    mu = rng.normal(size=K)                         # true quality of each action
    z = rng.normal(scale=1.5, size=K)               # a peaked starting policy (like an SFT model)
    h0, kls = entropy(softmax(z)), []
    for _ in range(ITERS):
        a = rng.choice(K, size=BATCH, p=softmax(z))
        r = mu[a] + 2 * rng.normal(size=BATCH)      # noisy reward model
        z, kl = update(z, a, r - r.mean(), clip)
        kls.append(kl)
    p = softmax(z)
    return p @ mu - mu.max(), h0, entropy(p), kls[0], float(p[mu.argmax()] > 0.5)

print(f"{'':9s} {'final J - best':>14} {'entropy start -> end':>21} {'KL of 1st update':>17} {'found best':>11}")
for clip in (False, True):
    res = np.array([train(clip, s) for s in range(300)]).mean(0)
    name = "PPO clip" if clip else "no clip"
    print(f"{name:9s} {res[0]:14.3f} {res[1]:10.2f} -> {res[2]:.2f}    {res[3]:17.3f} {res[4]:10.0%}")
print(round(float(res[0]), 2))
