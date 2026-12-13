# One prompt, a group of 6 sampled answers, 0/1 rewards from a verifier.
# The same rewards give different advantages under each method's baseline.
import numpy as np

r = np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0])
k = len(r)

reinforce = r - 0.5                                  # moving-average baseline, say 0.5
rloo = r - (r.sum() - r) / (k - 1)                   # mean of the OTHER k-1 answers
grpo = (r - r.mean()) / (r.std() + 1e-6)             # group z-score (DeepSeekMath)
dr_grpo = r - r.mean()                               # Dr. GRPO: no std division

for name, a in [("REINFORCE", reinforce), ("RLOO", rloo), ("GRPO", grpo), ("Dr. GRPO", dr_grpo)]:
    print(f"{name:10s}", np.round(a, 3))

# RLOO is the group-mean advantage scaled by k/(k-1)
print("RLOO / (r - mean) =", np.round(rloo[0] / dr_grpo[0], 3), " k/(k-1) =", round(k / (k - 1), 3))

# A group where every answer is right carries no signal for group baselines
same = np.ones(6)
print("all-correct group, GRPO advantages:", (same - same.mean()) / (same.std() + 1e-6))

# PPO clipped objective for one token: min(ratio*A, clip(ratio, 1-eps, 1+eps)*A)
eps = 0.2
for A in (+1.0, -1.0):
    for ratio in (0.5, 1.0, 1.5):
        obj = min(ratio * A, np.clip(ratio, 1 - eps, 1 + eps) * A)
        print(f"A={A:+.0f} ratio={ratio:.1f} -> clipped objective {obj:+.2f}")
print(round(float(grpo[0]), 3))
