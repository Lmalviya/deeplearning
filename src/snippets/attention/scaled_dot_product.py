import numpy as np

np.set_printoptions(precision=3, suppress=True)


def softmax(x, axis=-1):
    """Numerically stable softmax: subtract the max before exponentiating."""
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def scaled_dot_product_attention(Q, K, V, mask=None):
    """
    Q: (..., n_q, d_k)   K: (..., n_k, d_k)   V: (..., n_k, d_v)
    mask: broadcastable to (..., n_q, n_k); True = keep, False = block.
    Returns (output (..., n_q, d_v), weights (..., n_q, n_k)).
    """
    d_k = Q.shape[-1]
    scores = Q @ np.swapaxes(K, -1, -2) / np.sqrt(d_k)    # (..., n_q, n_k)
    if mask is not None:
        scores = np.where(mask, scores, -1e9)             # mask BEFORE softmax
    weights = softmax(scores, axis=-1)                    # each query row sums to 1
    return weights @ V, weights


# Tiny worked example: 3 tokens, d_k = 4, d_v = 2
tokens = ["the", "cat", "sat"]
Q = np.array([[1.0, 0.0, 1.0, 0.0],
              [0.0, 2.0, 0.0, 1.0],
              [0.5, 1.0, 0.0, 1.5]])
K = np.array([[1.0, 0.0, 1.0, 0.0],
              [0.0, 1.0, 0.0, 1.0],
              [1.0, 1.0, 0.0, 0.0]])
V = np.array([[1.0, 0.0],
              [0.0, 1.0],
              [0.5, 0.5]])

out, w = scaled_dot_product_attention(Q, K, V)
print("Q", Q.shape, " K", K.shape, " V", V.shape)
print("weights", w.shape, "\n", w)
print("row sums:", w.sum(axis=-1))
print("output", out.shape, "\n", out)
for t, row in zip(tokens, w):
    print(f"{t!r:>6} attends most to {tokens[row.argmax()]!r} ({row.max():.2f})")
