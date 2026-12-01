# Distance & Similarity Metrics: Complete Study Notes

*Euclidean Distance • Dot Product • Cosine Similarity — what they are, how they're built, and how they relate*

---

## 1. What Does "Distance" Actually Mean?

In everyday data science conversation, people use "distance" loosely to mean "how different two things are." In mathematics, though, a function only earns the title **metric** (a true distance function) if it obeys **four axioms** for all points $\mathbf{u}, \mathbf{v}, \mathbf{w}$ in a space:

| # | Axiom | Formal statement | Plain meaning |
|---|-------|-------------------|----------------|
| 1 | Non-negativity | $d(\mathbf{u}, \mathbf{v}) \geq 0$ | Distance is never negative |
| 2 | Identity of indiscernibles | $d(\mathbf{u}, \mathbf{v}) = 0 \iff \mathbf{u} = \mathbf{v}$ | Zero distance means it's the *same* point |
| 3 | Symmetry | $d(\mathbf{u}, \mathbf{v}) = d(\mathbf{v}, \mathbf{u})$ | Home→work equals work→home |
| 4 | Triangle inequality | $d(\mathbf{u}, \mathbf{w}) \leq d(\mathbf{u}, \mathbf{v}) + d(\mathbf{v}, \mathbf{w})$ | A detour is never shorter than the direct path |

**Why this matters:** Euclidean distance satisfies all four and is a true metric. **Cosine similarity and the dot product are not true metrics** — they fail the triangle inequality and (for dot product) even non-negativity and identity of indiscernibles. That doesn't make them useless — it just means they measure something different (*orientation*, not *distance*) and you shouldn't assume metric-space guarantees (like those used in some indexing/search-pruning algorithms) automatically hold for them.

---

## 2. Foundation: Vector Norms

A **norm** measures the magnitude ("length") of a single vector from the origin. Before comparing two vectors, it helps to understand how we measure the size of one. Let $\mathbf{u} = [u_1, u_2, \dots, u_n]$.

### 2.1 The General Pattern: $L_p$ Norms

Both norms below are actually special cases of a broader family, the **$L_p$ (Minkowski) norm**:

$$\Vert \mathbf{u} \Vert_p = \left( \sum_{i=1}^{n} |u_i|^p \right)^{1/p}, \quad p \geq 1$$

Different values of $p$ trace out different notions of "size," and — when applied to the *difference* between two vectors — different notions of distance <cite index="3-1">Minkowski distance generalizes both Euclidean and Manhattan distances, becoming Euclidean when p=2 and Manhattan when p=1, which gives it flexibility to adapt to different problem spaces</cite>. As $p \to \infty$, the formula converges to the **Chebyshev / $L_\infty$ distance** <cite index="2-1">which takes the maximum absolute difference across dimensions</cite> — useful for "worst-case" comparisons (e.g., a king's-move distance on a chessboard).

### 2.2 The $L_1$ Norm (Manhattan / Taxicab Norm) — $p=1$

$$\Vert \mathbf{u} \Vert_1 = \sum_{i=1}^{n} |u_i|$$

Picture driving through a city grid: you can't cut diagonally through buildings, only move along right-angle streets. <cite index="10-1">Manhattan distance is also called the city block or taxicab distance</cite>, and it is <cite index="8-1">more robust to outliers than Euclidean distance, since deviations aren't amplified by squaring</cite>.

### 2.3 The $L_2$ Norm (Euclidean Norm) — $p=2$

$$\Vert \mathbf{u} \Vert_2 = \sqrt{\sum_{i=1}^{n} u_i^2}$$

This is the "as the crow flies" straight-line length — the one matching our physical intuition of space.

### 2.4 Quick Reference: Norm Family

| $p$ | Name | Formula | Geometric intuition |
|---|---|---|---|
| 1 | Manhattan / Taxicab | $\sum \vert u_i \vert$ | Grid-street travel |
| 2 | Euclidean | $\sqrt{\sum u_i^2}$ | Straight-line ("as the crow flies") |
| $\to \infty$ | Chebyshev | $\max_i \vert u_i \vert$ | Worst single-dimension gap |

---

## 3. The Three Core Metrics, In Depth

### 3.1 Euclidean Distance

The $L_2$ norm applied to the *difference* of two vectors — the physical straight-line distance between two points.

$$d(\mathbf{u}, \mathbf{v}) = \Vert \mathbf{u} - \mathbf{v} \Vert_2 = \sqrt{\sum_{i=1}^{n} (u_i - v_i)^2}$$

**Characteristics:**
- **Range:** $[0, \infty)$
- **True metric** — obeys all four axioms above.
- **Scale-sensitive**: multiplying a vector by 10 changes its Euclidean distance from everything else dramatically. This means unscaled features (e.g., "income in dollars" next to "age in years") can silently dominate the distance calculation — a common reason practitioners standardize/normalize data first.
- **Typical uses:** k-means clustering (centroids are means, which pair naturally with squared Euclidean distance), k-nearest neighbors on physically meaningful or pre-scaled features, anomaly detection.

### 3.2 Dot Product (Inner Product)

Multiply corresponding elements and sum them.

$$\mathbf{u} \cdot \mathbf{v} = \sum_{i=1}^{n} u_i v_i$$

Geometrically:

$$\mathbf{u} \cdot \mathbf{v} = \Vert \mathbf{u} \Vert_2 \, \Vert \mathbf{v} \Vert_2 \, \cos(\theta)$$

where $\theta$ is the angle between the vectors.

**Characteristics:**
- **Range:** $(-\infty, \infty)$
- **Not a distance metric** at all (fails non-negativity and identity of indiscernibles — e.g. two different but orthogonal vectors give a dot product of 0, same as two identical zero vectors).
- Captures **both** direction *and* magnitude — two vectors pointing the same way but with larger magnitude produce a larger dot product.
- **Typical uses:** recommendation engines (matching "how much a user wants something" with "how much an item has that quality"), and — critically — the default similarity score in many vector databases because it's the cheapest operation (just multiply-and-add, no square roots).

### 3.3 Cosine Similarity

Divide the dot product by the product of the $L_2$ norms — this strips away magnitude and isolates pure direction.

$$\text{Sim}_{\cos}(\mathbf{u}, \mathbf{v}) = \cos(\theta) = \frac{\mathbf{u} \cdot \mathbf{v}}{\Vert \mathbf{u} \Vert_2 \, \Vert \mathbf{v} \Vert_2} = \frac{\sum u_i v_i}{\sqrt{\sum u_i^2}\sqrt{\sum v_i^2}}$$

**Characteristics:**
- **Range:** $[-1, 1]$ in general (often $[0, 1]$ for text embeddings or other strictly positive-valued domains).
- **Not a true metric** (fails the triangle inequality). *Note:* $1 - \cos(\theta)$ is sometimes called "cosine distance," but even that quantity is not a proper metric.
- **Magnitude-invariant**: scaling a vector by 1000× doesn't change its cosine similarity to anything, since only the angle matters.
- **Typical uses:** text/document similarity (where document length shouldn't matter, only topic/direction), embedding search, plagiarism detection.

### 3.4 Side-by-Side Snapshot

| Property | Euclidean Distance | Dot Product | Cosine Similarity |
|---|---|---|---|
| Measures | Straight-line distance | Direction + magnitude alignment | Direction only |
| Range | $[0, \infty)$ | $(-\infty, \infty)$ | $[-1, 1]$ |
| True metric? | ✅ Yes | ❌ No | ❌ No |
| Sensitive to magnitude? | Yes | Yes | No (invariant) |
| "Best match" is... | Minimum | Maximum | Maximum (→1) |
| Cheapest to compute? | No (needs a sqrt) | ✅ Yes (mult + add only) | No (needs 2 sqrts + a divide) |

---

## 4. The Bridge: How Normalization Unifies All Three

### 4.1 $L_2$ Normalization

Take a vector and divide it by its own $L_2$ norm:

$$\hat{\mathbf{u}} = \frac{\mathbf{u}}{\Vert \mathbf{u} \Vert_2}$$

This forces $\Vert \hat{\mathbf{u}} \Vert_2 = 1$ exactly. Geometrically, every $L_2$-normalized vector lands on the surface of a **unit hypersphere** — all that's left to compare between two normalized vectors is their *angle*.

### 4.2 Relationship A — Cosine Similarity Collapses into the Dot Product

If $\Vert \hat{\mathbf{u}} \Vert_2 = \Vert \hat{\mathbf{v}} \Vert_2 = 1$, the cosine formula's denominator becomes $1 \times 1 = 1$:

$$\text{Sim}_{\cos}(\hat{\mathbf{u}}, \hat{\mathbf{v}}) = \frac{\hat{\mathbf{u}} \cdot \hat{\mathbf{v}}}{1 \cdot 1} = \hat{\mathbf{u}} \cdot \hat{\mathbf{v}}$$

🎯 **Consequence:** on normalized vectors, computing cosine similarity *is* computing the dot product. This is a huge computational shortcut at scale.

### 4.3 Relationship B — Euclidean Distance Locks to Cosine Similarity

Expand squared Euclidean distance between two normalized vectors using the identity $\Vert\mathbf{a}-\mathbf{b}\Vert_2^2 = \Vert\mathbf{a}\Vert_2^2 + \Vert\mathbf{b}\Vert_2^2 - 2(\mathbf{a}\cdot\mathbf{b})$:

$$d(\hat{\mathbf{u}}, \hat{\mathbf{v}})^2 = \Vert \hat{\mathbf{u}} \Vert_2^2 + \Vert \hat{\mathbf{v}} \Vert_2^2 - 2(\hat{\mathbf{u}} \cdot \hat{\mathbf{v}})$$

Since both norms equal 1, and the dot product now equals cosine similarity (from 4.2):

$$d(\hat{\mathbf{u}}, \hat{\mathbf{v}})^2 = 2\big(1 - \text{Sim}_{\cos}(\hat{\mathbf{u}}, \hat{\mathbf{v}})\big)$$

$$d(\hat{\mathbf{u}}, \hat{\mathbf{v}}) = \sqrt{2\big(1 - \text{Sim}_{\cos}(\hat{\mathbf{u}}, \hat{\mathbf{v}})\big)}$$

**Takeaway:** once vectors sit on the unit hypersphere, Euclidean distance, dot product, and cosine similarity all measure the *exact same underlying angle* — they just express it on different numeric scales. Ranking results by any one of them, on normalized vectors, gives the **identical ranking order** as the other two.

---

## 5. Summary Matrix (After $L_2$ Normalization)

| Metric | Equals... | Optimized (most similar) at |
|---|---|---|
| Dot Product | Cosine Similarity | Maximized (→ 1) |
| Cosine Similarity | Dot Product | Maximized (→ 1) |
| Euclidean Distance | $\sqrt{2(1 - \text{Dot Product})}$ | Minimized (→ 0) |

---

## 6. Practical Guidance

- **Most modern embedding models** (OpenAI's `text-embedding-3`, Cohere, many HuggingFace sentence-transformers) output vectors that are already $L_2$-normalized by default.
- Because of Relationship A, when configuring a vector database (Pinecone, Milvus, Qdrant, FAISS, etc.), choosing **Dot Product / Inner Product (IP)** as the index metric on pre-normalized vectors gives mathematically identical rankings to cosine similarity — but is cheaper to compute, since it skips the square-root and division steps.
- **Choosing a norm/metric for raw (non-embedding) tabular features:**
  - Use **Euclidean ($L_2$)** for continuous, similarly-scaled, "physically meaningful" features (physical coordinates, sensor data), and when you want a true metric with standard geometric guarantees.
  - <cite index="4-1">Use Manhattan (L1) when you want robustness to outliers, for sparse data, or for LASSO-style / discrete-grid problems</cite>; it does not amplify large single-dimension deviations the way squaring does.
  - Use **Chebyshev ($L_\infty$)** when the worst single-dimension mismatch is what matters (e.g., tolerance checks, chessboard-style problems).
  - If unsure between $L_1$ and $L_2$, **Minkowski distance with tunable $p$** lets you treat it as a hyperparameter <cite index="7-1">and this generalized family remains a valid metric for any p ≥ 1</cite>.
- **Always standardize/scale features first** if you're using Euclidean or Manhattan distance on tabular data — otherwise a feature measured in the thousands (like salary) will dwarf one measured in single digits (like age), regardless of which is actually more informative.
- Remember: because cosine similarity and the dot product are *not* true metrics, don't plug them into algorithms (e.g., some spatial index/pruning structures) that assume the triangle inequality holds — verify the algorithm supports non-metric similarity first.

---

## 7. Worked Numeric Example

Let $\mathbf{u} = [3, 4]$ and $\mathbf{v} = [4, 3]$.

**Norms:**
$$\Vert \mathbf{u} \Vert_2 = \sqrt{3^2+4^2} = 5, \qquad \Vert \mathbf{v} \Vert_2 = \sqrt{4^2+3^2} = 5$$

**Euclidean distance:**
$$d(\mathbf{u},\mathbf{v}) = \sqrt{(3-4)^2 + (4-3)^2} = \sqrt{1+1} = \sqrt{2} \approx 1.414$$

**Dot product:**
$$\mathbf{u}\cdot\mathbf{v} = (3)(4)+(4)(3) = 24$$

**Cosine similarity:**
$$\text{Sim}_{\cos} = \frac{24}{5 \times 5} = \frac{24}{25} = 0.96$$

**Now normalize both vectors** ($\hat{\mathbf{u}} = [0.6, 0.8]$, $\hat{\mathbf{v}} = [0.8, 0.6]$) and check Relationship B:

$$\sqrt{2(1-0.96)} = \sqrt{0.08} \approx 0.283$$

Compare that to the direct Euclidean distance between the *normalized* vectors:
$$\Vert \hat{\mathbf{u}}-\hat{\mathbf{v}} \Vert_2 = \sqrt{(0.6-0.8)^2+(0.8-0.6)^2} = \sqrt{0.08} \approx 0.283 \; ✓$$

They match exactly — confirming the bridge formula from Section 4.3.

---

### Sources consulted
- Wikipedia — Minkowski distance
- DataCamp — "Minkowski Distance: A Comprehensive Guide"
- KDnuggets — "Distance Metrics: Euclidean, Manhattan, Minkowski, Oh My!"
- ScienceDirect Topics — "Minkowski Distance" overview
- RedCrab Software — Minkowski Distance Calculator reference