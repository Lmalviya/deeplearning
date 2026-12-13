# Three GRPO effects with 0/1 (verifier) rewards and groups of G = 8 answers per prompt.
import numpy as np

rng = np.random.default_rng(0)
G = 8

# 1) Zero-signal groups: if all 8 answers are right (or all wrong), every advantage is 0.
print("1) share of prompts whose group gives NO gradient, by the model's success rate p:")
for p in (0.02, 0.1, 0.5, 0.9, 0.98):
    print(f"   p = {p:4.2f}: {p**G + (1 - p)**G:6.1%}")

# 2) Dividing by the group std reweights prompts by difficulty.
#    Gradient weight of a prompt ~ mean |advantage| over its group.
print("\n2) mean |advantage| per prompt (q = share of the group that is correct):")
print(f"   {'q':>5} {'r - mean (Dr. GRPO)':>20} {'(r - mean)/std (GRPO)':>22} {'GRPO / Dr. GRPO':>16}")
for k in (1, 2, 4, 6, 7):
    r = np.array([1.0] * k + [0.0] * (G - k))
    a_mean = r - r.mean()
    a_std = a_mean / r.std()
    print(f"   {k/G:5.3f} {np.abs(a_mean).mean():20.3f} {np.abs(a_std).mean():22.3f} {np.abs(a_std).mean()/np.abs(a_mean).mean():16.2f}")

# 3) Length bias: how hard is each TOKEN pushed? One group: 2 right answers (100 tokens each),
#    a short wrong one (100 tokens) and a long wrong one (1000 tokens), 4 more wrong ones of 300.
L = np.array([100, 100, 100, 1000, 300, 300, 300, 300])
r = np.array([1, 1, 0, 0, 0, 0, 0, 0], dtype=float)
A = (r - r.mean()) / r.std()
L_MAX = 1000
print("\n3) push per token (|A| x token weight, x1000) for each aggregation:")
print(f"   {'answer':22s} {'A':>6} {'GRPO 1/(G|o|)':>14} {'DAPO 1/sum|o|':>14} {'Dr.GRPO 1/(G L_max)':>20}")
for i, name in [(0, "right, 100 tokens"), (2, "wrong, 100 tokens"), (3, "wrong, 1000 tokens")]:
    print(f"   {name:22s} {A[i]:6.2f} {abs(A[i])/(G*L[i])*1000:14.3f} {abs(A[i])/L.sum()*1000:14.3f} {abs(A[i])/(G*L_MAX)*1000:20.3f}")
print("   GRPO pushes each token of the long wrong answer 10x less than the short wrong one.")
print(round(0.5**G * 2, 4))
