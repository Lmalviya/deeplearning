# Estimate KL(pi_theta || pi_ref) at one token position from SAMPLED tokens only,
# with Schulman's three estimators, and compare with the exact KL over the vocabulary.
# Samples come from the policy (x ~ pi_theta), and r = pi_ref(x) / pi_theta(x).
import numpy as np

rng = np.random.default_rng(0)

def exact_kl(p, q):
    return float(np.sum(p * np.log(p / q)))

def estimators(pi, ref, n):
    x = rng.choice(len(pi), size=n, p=pi)      # tokens the policy actually generated
    log_r = np.log(ref[x]) - np.log(pi[x])     # only two log-probs per sampled token
    k1 = -log_r
    k2 = 0.5 * log_r ** 2
    k3 = np.exp(log_r) - 1 - log_r
    return k1, k2, k3

ref = np.array([0.40, 0.25, 0.15, 0.10, 0.06, 0.04])   # reference model's next-token probs
cases = {
    "close (early in training)": np.array([0.42, 0.26, 0.14, 0.09, 0.05, 0.04]),
    "far (after lots of RL)   ": np.array([0.10, 0.05, 0.05, 0.05, 0.05, 0.70]),
}
for name, pi in cases.items():
    kl = exact_kl(pi, ref)
    k1, k2, k3 = estimators(pi, ref, 200_000)
    print(f"{name}: exact KL = {kl:.4f}")
    for lab, k in (("k1", k1), ("k2", k2), ("k3", k3)):
        print(f"   {lab}: bias/KL = {(k.mean() - kl) / kl:+.3f}   std/KL = {k.std() / kl:7.2f}"
              f"   negative samples = {np.mean(k < 0):.0%}")

# Schulman's own check: q = N(0,1) sampled, p = N(0.1,1); true KL = 0.005
x = rng.normal(0.0, 1.0, size=2_000_000)
log_r = -0.5 * (x - 0.1) ** 2 + 0.5 * x ** 2           # log p(x) - log q(x)
for lab, k in (("k1", -log_r), ("k2", 0.5 * log_r ** 2), ("k3", np.exp(log_r) - 1 - log_r)):
    print(f"Gaussian {lab}: bias/KL = {(k.mean() - 0.005) / 0.005:+.3f}  std/KL = {k.std() / 0.005:.2f}")

_, _, k3 = estimators(cases["far (after lots of RL)   "], ref, 200_000)
print(round(float(k3.std() / exact_kl(cases["far (after lots of RL)   "], ref)), 2))
