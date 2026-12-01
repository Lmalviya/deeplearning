import numpy as np


def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def causal_mask(n):
    """
    Return an (n, n) boolean array where mask[i, j] is True
    when query i is allowed to attend to key j (j <= i).
    """
    # TODO: your code here
    raise NotImplementedError


def causal_attention(Q, K, V):
    """Scaled dot-product attention where token i only sees tokens 0..i."""
    d_k = Q.shape[-1]
    scores = Q @ K.T / np.sqrt(d_k)
    # TODO: apply causal_mask so blocked positions get ~zero weight
    weights = softmax(scores, axis=-1)
    return weights @ V, weights


# --- tests: don't edit below -------------------------------------------
rng = np.random.default_rng(1)
Q, K, V = (rng.normal(size=(4, 8)) for _ in range(3))
m = causal_mask(4)
assert m.shape == (4, 4) and m.dtype == bool, "mask must be (n, n) bool"
out, w = causal_attention(Q, K, V)
assert np.allclose(np.triu(w, k=1), 0), "future positions must get zero weight"
assert np.allclose(w.sum(-1), 1), "rows must still sum to 1"
assert np.allclose(out[0], V[0]), "the first token can only see itself"
print("All tests passed")
print(np.round(w, 2))
