# Best-of-N against an imperfect reward model: the proxy score keeps rising with N,
# the true (gold) quality rises, then falls. A toy version of Gao et al. (2022).
#
# Each sampled response has a real quality q and a "hack" feature h (say, length or
# flattery). The proxy RM over-rewards h:  proxy = q + h.  Humans dislike too much of it:
# gold = q - 0.4 h^2.  Picking the max-proxy sample of N picks large h as N grows.
import numpy as np

rng = np.random.default_rng(0)
trials = 4000
print(f"{'N':>5} {'KL_bon':>7} {'proxy':>7} {'gold':>7}")
best = (-9, 0)
for n in (1, 2, 4, 8, 16, 32, 64, 128, 256, 1024):
    q = rng.normal(size=(trials, n))
    h = rng.normal(size=(trials, n))
    proxy, gold = q + h, q - 0.4 * h**2
    pick = proxy.argmax(1)
    rows = np.arange(trials)
    kl = np.log(n) - (n - 1) / n                  # KL(best-of-n || policy), Stiennon et al. / Gao et al.
    g = gold[rows, pick].mean()
    print(f"{n:5d} {kl:7.2f} {proxy[rows, pick].mean():7.2f} {g:7.2f}")
    best = max(best, (g, n))
print("gold peaks at N =", best[1])
print(best[1])
