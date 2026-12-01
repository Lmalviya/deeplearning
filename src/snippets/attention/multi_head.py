import numpy as np

rng = np.random.default_rng(0)


def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def attention(Q, K, V, mask=None):
    scores = Q @ np.swapaxes(K, -1, -2) / np.sqrt(Q.shape[-1])
    if mask is not None:
        scores = np.where(mask, scores, -1e9)
    w = softmax(scores, axis=-1)
    return w @ V, w


class MultiHeadAttention:
    def __init__(self, d_model, num_heads):
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.h, self.d_k = num_heads, d_model // num_heads
        s = 1 / np.sqrt(d_model)
        self.W_q, self.W_k, self.W_v, self.W_o = (
            rng.normal(0, s, (d_model, d_model)) for _ in range(4))

    def split_heads(self, x):
        # (B, n, d_model) -> (B, h, n, d_k)
        B, n, _ = x.shape
        return x.reshape(B, n, self.h, self.d_k).transpose(0, 2, 1, 3)

    def __call__(self, x_q, x_kv=None, mask=None, verbose=False):
        x_kv = x_q if x_kv is None else x_kv            # self- vs cross-attention
        Q = self.split_heads(x_q @ self.W_q)
        K = self.split_heads(x_kv @ self.W_k)
        V = self.split_heads(x_kv @ self.W_v)
        out, w = attention(Q, K, V, mask)               # (B, h, n_q, d_k)
        B, h, n_q, d_k = out.shape
        concat = out.transpose(0, 2, 1, 3).reshape(B, n_q, h * d_k)
        y = concat @ self.W_o                           # (B, n_q, d_model)
        if verbose:
            for name, a in [("x", x_q), ("Q/K/V per head", Q), ("weights", w),
                            ("heads out", out), ("concat", concat), ("output", y)]:
                print(f"{name:>15}: {a.shape}")
        return y, w


B, n, d_model, h = 2, 5, 16, 4
x = rng.normal(size=(B, n, d_model))
mha = MultiHeadAttention(d_model, h)
y, w = mha(x, verbose=True)

print("\nEach head's weights still sum to 1 per query:", np.allclose(w.sum(-1), 1))
print("Head 0, sequence 0 attention (rounded):")
print(np.round(w[0, 0], 2))

# Cost check: the score tensor alone has B*h*n*n entries.
for n_big in (512, 4096, 32768):
    print(f"n={n_big:>6}: {B*h*n_big*n_big/1e6:>10.1f} M attention scores")
