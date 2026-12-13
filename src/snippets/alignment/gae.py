# GAE on a 10-token "completion" with one outcome reward at the end.
# Each token is 0 or 1 (policy: 50/50). Reward 1 at the end if at least 6 tokens are 1.
# We know the true V, so we can measure what each lambda gets right and wrong when the
# critic V_hat is imperfect (shrunk toward 0.5 plus a little noise, like a half-trained critic).
import numpy as np
from math import comb

T, NEED, GAMMA = 10, 6, 1.0
rng = np.random.default_rng(0)

def V(t, c):                         # true value: P(at least NEED ones by the end | c ones after t tokens)
    left = T - t
    return sum(comb(left, k) for k in range(max(0, NEED - c), left + 1)) / 2**left

noise = {(t, c): rng.normal(scale=0.05) for t in range(T + 1) for c in range(t + 1)}
def V_hat(t, c):                     # imperfect critic; the terminal value is exactly 0
    return 0.0 if t == T else 0.5 + 0.6 * (V(t, c) - 0.5) + noise[(t, c)]

def gae(lam, n_traj=4000):
    """Returns: average error of the advantage GAP between the two actions (this is what
    the gradient uses), and the average noise (std) of A_hat for a fixed state and action."""
    rows = []                                          # (t, c, action, A_hat, A_true)
    for _ in range(n_traj):
        acts = rng.integers(0, 2, size=T)
        cs = np.concatenate([[0], np.cumsum(acts)])    # count of ones before each token
        R = float(cs[-1] >= NEED)
        deltas = [(R if t == T - 1 else 0.0) + GAMMA * V_hat(t + 1, cs[t + 1]) - V_hat(t, cs[t]) for t in range(T)]
        A, run = np.zeros(T), 0.0
        for t in reversed(range(T)):                   # A_t = delta_t + gamma*lambda*A_{t+1}
            run = deltas[t] + GAMMA * lam * run
            A[t] = run
        for t in range(T):
            rows.append((t, cs[t], acts[t], A[t], V(t + 1, cs[t + 1]) - V(t, cs[t])))
    rows = np.array(rows)
    gap_err, noise_std, n = 0.0, 0.0, 0
    for t in range(T):
        for c in range(t + 1):
            m = (rows[:, 0] == t) & (rows[:, 1] == c)
            m0, m1 = m & (rows[:, 2] == 0), m & (rows[:, 2] == 1)
            if m0.sum() < 20 or m1.sum() < 20:
                continue
            est_gap = rows[m1, 3].mean() - rows[m0, 3].mean()
            true_gap = rows[m1, 4].mean() - rows[m0, 4].mean()
            gap_err += abs(est_gap - true_gap)
            noise_std += (rows[m1, 3].std() + rows[m0, 3].std()) / 2
            n += 1
    return gap_err / n, noise_std / n

print(f"{'lambda':>6} {'bias (gap error)':>17} {'noise (std)':>12}")
for lam in (0.0, 0.5, 0.9, 0.95, 1.0):
    b, s = gae(lam)
    print(f"{lam:6.2f} {b:17.3f} {s:12.3f}")
print("lambda = 0 is one-step TD (uses the critic, low noise); lambda = 1 is Monte Carlo (ignores the critic's errors, high noise)")
print(round(gae(1.0)[0], 2))
