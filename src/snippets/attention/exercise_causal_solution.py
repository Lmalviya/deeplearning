import numpy as np


def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def causal_mask(n):
    # Lower triangle (including the diagonal) is visible.
    return np.tril(np.ones((n, n), dtype=bool))


def causal_attention(Q, K, V):
    d_k = Q.shape[-1]
    scores = Q @ K.T / np.sqrt(d_k)
    # Mask BEFORE softmax: blocked scores become -inf, so exp(...) = 0
    # and the remaining weights still sum to 1.
    scores = np.where(causal_mask(len(Q)), scores, -np.inf)
    weights = softmax(scores, axis=-1)
    return weights @ V, weights


rng = np.random.default_rng(1)
Q, K, V = (rng.normal(size=(4, 8)) for _ in range(3))
m = causal_mask(4)
assert m.shape == (4, 4) and m.dtype == bool
out, w = causal_attention(Q, K, V)
assert np.allclose(np.triu(w, k=1), 0)
assert np.allclose(w.sum(-1), 1)
assert np.allclose(out[0], V[0])
print("All tests passed")
print(np.round(w, 2))
