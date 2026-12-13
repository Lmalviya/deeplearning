# Train a reward model with the Bradley-Terry loss on noisy pairwise preferences.
# Responses are feature vectors; people prefer by a hidden utility u = w_true . features,
# but noisily: P(A preferred over B) = sigmoid(u_A - u_B).  A linear "RM" r = w . features
# is fit by gradient descent on  -log sigmoid(r_chosen - r_rejected).
import numpy as np

rng = np.random.default_rng(0)
d = 6
w_true = rng.normal(size=d)
sig = lambda z: 1 / (1 + np.exp(-z))

def make_pairs(n, scale=1.0):
    a, b = rng.normal(size=(n, d)), rng.normal(size=(n, d))
    p_a = sig(scale * (a - b) @ w_true)              # human noise: sometimes prefer the worse one
    a_wins = rng.random(n) < p_a
    chosen = np.where(a_wins[:, None], a, b)
    rejected = np.where(a_wins[:, None], b, a)
    return chosen, rejected

def train(chosen, rejected, steps=500, lr=0.5):
    w = np.zeros(d)
    for _ in range(steps):
        margin = (chosen - rejected) @ w             # r_chosen - r_rejected
        grad = -((1 - sig(margin))[:, None] * (chosen - rejected)).mean(0)
        w -= lr * grad                               # pairs the RM gets wrong (sigmoid ~ 0) get the biggest push
    return w

def accuracy(w, chosen, rejected):
    return ((chosen - rejected) @ w > 0).mean()

ch, rj = make_pairs(5000)
te_c, te_r = make_pairs(20000)
w = train(ch, rj)
print(f"held-out accuracy: RM = {accuracy(w, te_c, te_r):.3f}   "
      f"the TRUE utility itself = {accuracy(w_true, te_c, te_r):.3f}  <- ceiling set by label noise")
print("cosine(w_RM, w_true) =", round(float(w @ w_true / np.linalg.norm(w) / np.linalg.norm(w_true)), 3))

# Shift invariance: adding a constant to every score changes no prediction and no loss.
x = rng.normal(size=(3, d))
r = x @ w
print("scores:", np.round(r, 2), " scores + 100:", np.round(r + 100, 2))
print("P(0 beats 1):", round(float(sig(r[0] - r[1])), 3), "  after +100:", round(float(sig((r[0] + 100) - (r[1] + 100))), 3))

# Less label noise -> higher ceiling. scale multiplies the utility gap people perceive.
for scale in (0.3, 1.0, 3.0):
    c, rr = make_pairs(20000, scale)
    print(f"label-noise scale {scale}: best possible accuracy = {accuracy(w_true, c, rr):.3f}")
print(round(float(accuracy(w, te_c, te_r)), 2))
