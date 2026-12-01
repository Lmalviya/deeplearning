# K-Means, Part 5: Scale and Production

> **How to read this.** This part is about mechanisms: where the time goes, and which idea removes which part of it. Every example is small enough to check by hand; there are no benchmark numbers, because speed-ups depend on hardware and data, and interviewers care about *why* a technique works and when it fails.
>
> **Part 5 covers:** the cost formula and its five levers, mini-batch K-means (as a running mean and as SGD), why it cannot follow drift, triangle-inequality pruning (Elkan, Hamerly), distances as one matrix multiplication and its precision trap, training on a sample and very large K, distributed K-means, streaming summaries, and the production lifecycle: serving, keeping cluster IDs consistent, monitoring.
>
> **Prerequisite:** Part 1 (complexity, running Lloyd by hand), Part 3 (k-means|| and initialization).

---

## 1. Where the time goes, and the five levers

Part 1 derived the cost of Lloyd's algorithm: each iteration compares every point (n) with every center (K), and each comparison touches every feature (d), repeated for T iterations:

$$\text{time} \approx n \cdot K \cdot d \cdot T$$

At big-tech scale, take n = 10⁹ users, K = 10,000 clusters, d = 256 embedding dimensions. One iteration is 10⁹ × 10⁴ × 256 ≈ 2.6 × 10¹⁵ multiply-adds. That is not something you run naively, every night, for 20 iterations.

The formula itself tells you where to attack. Each factor has its own techniques:

![Figure 1](assets/05_scale_production/figure_1.png)

| Lever | Idea | Section |
|---|---|---|
| **n** | Don't look at all points every step: mini-batches, or train on a sample and assign everyone once | 2, 5 |
| **K** | Don't compute every point-center distance: prune with the triangle inequality, or search centers with a tree/ANN index | 3, 5 |
| **d** | Make each distance cheaper: reduce dimensions, compute all distances as one matrix multiply on a GPU | 4 |
| **T** | Need fewer iterations: good initialization, warm-start from the previous model | Part 3, 8 |
| **Machines** | Split the points across workers; only sums and counts travel | 6 |

A strong interview answer names the factor first, then the technique. "The assignment step is O(n·K·d) and dominates, so I would attack n with mini-batches, K with pruning, d with PCA, and parallelize across machines."

---

## 2. Mini-batch K-means

### 2.1 Intuition

To know roughly where a cluster's mean is, you do not need every point. A few hundred random points from the cluster give a good estimate. Mini-batch K-means (Sculley, 2010) uses this: at each step, look at a small random batch of points, and nudge the centers toward them.

### 2.2 The running mean: the key formula

Suppose you average numbers one at a time. After n numbers the mean is μₙ. When number n+1 arrives:

$$\mu_{n+1} = \mu_n + \frac{1}{n+1}\,(x_{n+1} - \mu_n)$$

"Move toward the new point by 1/(count) of the gap." Check with 4, 8, 6: μ₁ = 4; μ₂ = 4 + ½(8 − 4) = 6; μ₃ = 6 + ⅓(6 − 6) = 6. That is the exact mean (4 + 8 + 6)/3 = 6.

So you can maintain an exact mean without storing the points: keep the current value and the count.

### 2.3 The algorithm

Each center keeps a count v (points it has received so far).

1. Draw a random batch of b points.
2. **Assign** each point in the batch to its nearest current center.
3. **Update**: for each batch point x assigned to center c:
   - v_c ← v_c + 1
   - η ← 1 / v_c
   - c ← c + η·(x − c)
4. Repeat for many batches.

Step 3 is the running-mean formula. Each center is therefore the average of **every point ever assigned to it**, using the assignment that point got at the time.

![Figure 2](assets/05_scale_production/figure_2.png)

*Left: a center starts on x₁ = 0, then four points at 10 arrive. It moves 5.00, then 1.67, then 0.83, then 0.50: each step is 1/count of the remaining gap. Right: the step size 1/count shrinks quickly, while a fixed step size (Section 2.6) stays constant.*

### 2.4 The SGD view (a favorite follow-up)

For one point, the K-means cost is ½‖x − c‖² (the ½ is just for neat derivatives). Its gradient with respect to the center is (c − x). A gradient descent step with learning rate η is:

$$c \leftarrow c - \eta\,(c - x) = c + \eta\,(x - c)$$

That is exactly step 3. **Mini-batch K-means is stochastic gradient descent on the K-means cost, with a per-center learning rate η = 1/count.** That particular learning rate is special: it makes the center an exact running mean. It also satisfies the classic SGD convergence conditions (step sizes that shrink, but whose sum still grows without bound).

A related fact: full Lloyd's update (jump to the mean) is a **Newton step** on the same cost, since the cost of a cluster is a perfect quadratic in its center. That is why full Lloyd converges in few iterations, while mini-batch takes many cheap ones.

### 2.5 What you gain and what you pay

**Gain:** each step costs O(b·K·d) instead of O(n·K·d), and does not depend on n. Centers usually get close to good positions after looking at only a small fraction of the data.

**Pay:**

1. **A slightly worse final answer.** Points assigned early, to centers that were still wrong, remain averaged in forever. Each center carries a little "memory" of its early mistakes, so the final cost is usually a little higher than full Lloyd's.
2. **The cost does not decrease at every step.** Each batch is random, so a step can make the cost on the full data go up. Full Lloyd never goes up (Part 1).
3. **No natural stopping point.** Lloyd stops when no point changes cluster. Mini-batch never "sees" all points at once, so implementations track a smoothed (moving-average) batch cost and stop when it stops improving for a while (scikit-learn's `max_no_improvement`), or after a fixed number of steps.
4. **Dead centers.** A center that rarely wins points keeps a small count and drifts poorly. scikit-learn re-seeds such centers (`reassignment_ratio`).

**Batch size b** is the main knob. Small b: cheaper, noisier steps, more sensitive to the random seed. Large b: smoother, each step closer to a full Lloyd step, but more expensive. As b grows toward n, mini-batch becomes ordinary Lloyd.

### 2.6 Why mini-batch K-means cannot follow drift

With η = 1/count, the newest point gets weight 1/(total points seen). After a million points, a new one barely moves the center. That is fine if the data never changes, and a problem if it does.

**Worked example (exact formula, no simulation).** A center has received 1,000 points with value 0. Then behavior changes and every new point has value 10. After t total points, the running mean is the average of 1,000 zeros and (t − 1,000) tens:

$$\mu_t = \frac{10\,(t - 1000)}{t}$$

At t = 2,000 the center is only at 5, halfway. To reach 9 it needs (t − 1,000)/t = 0.9, so **t = 10,000 points**: nine thousand points after the change.

**Fix: a fixed learning rate** (exponential forgetting). With η = 0.01, each step closes 1% of the gap, so the remaining gap after k new points is 10 × 0.99ᵏ. Half of the gap closes after about ln 2 / 0.01 ≈ **69 points**, and after 300 points the gap is 10 × 0.99³⁰⁰ ≈ 0.5.

![Figure 3](assets/05_scale_production/figure_3.png)

The trade-off: a fixed η never fully settles (the center keeps jittering with recent points), and a larger η reacts faster but is noisier. Spark's `StreamingKMeans` exposes exactly this as a **decay factor** or **half-life**: how quickly old data stops counting.

> **Interview question: "How does mini-batch K-means work, and what is the trade-off?"**
>
> **Model answer:** "Each step samples a small batch, assigns each batch point to its nearest current center, and moves that center toward the point by a step of 1 over the number of points that center has received so far. That learning rate makes each center an exact running mean of all points ever assigned to it. Equivalently, it is stochastic gradient descent on the K-means cost: the gradient of ½‖x − c‖² with respect to c is (c − x), with a per-center step size of 1/count.
>
> The gain is that each step costs O(b·K·d) instead of O(n·K·d), independent of n, and centers become good after seeing a small fraction of the data. The costs: the final answer is usually slightly worse, because early points assigned under wrong centers stay averaged in; the cost is not monotone; there is no natural convergence check, so you stop on a smoothed batch cost; and rarely updated centers need re-seeding. Batch size trades noise against cost per step. And because the learning rate decays, it cannot track drift, so for streams I would use a fixed learning rate or a decay factor."

---

## 3. Skipping distance computations: the triangle inequality

### 3.1 The key fact

Let x be a point, A its current center, and B another center. If

$$d(x, A) \le \tfrac{1}{2}\, d(A, B)$$

then B cannot be closer to x than A. **No need to compute d(x, B).**

**Proof (one line, using the triangle inequality d(A, B) ≤ d(A, x) + d(x, B)):**

d(x, B) ≥ d(A, B) − d(x, A) ≥ 2·d(x, A) − d(x, A) = d(x, A).

**Hand example.** x is 2 units from A, and A and B are 6 apart. Half of 6 is 3, and 2 ≤ 3, so B is skipped. Indeed, the boundary between A and B is 3 units from A, and x is inside that radius.

![Figure 4](assets/05_scale_production/figure_4.png)

*Left: any point inside the shaded disc (radius half the A–B distance) is guaranteed closer to A. Right: how the bounds stay valid across iterations.*

### 3.2 Making it work across iterations: bounds

Computing d(x, A) exactly every iteration would still cost something. The trick is to keep **bounds** that stay valid cheaply:

- an **upper bound** u(x) ≥ the true distance to x's own center;
- **lower bounds** l(x, j) ≤ the true distance to each other center j.

When centers move, the bounds are updated without touching the point, again by the triangle inequality:

- if x's own center moved by δ, the true distance grew by at most δ, so **u ← u + δ**;
- if center j moved by δⱼ, the true distance shrank by at most δⱼ, so **l(x, j) ← l(x, j) − δⱼ**.

Then for each point: if u(x) ≤ ½ × (distance from its center to the nearest other center), skip the point entirely. Otherwise, skip any center j with u(x) ≤ l(x, j). Only when a test fails do you compute the real distance (and tighten the bounds).

**Why this works so well:** after the first few iterations, centers move very little, so δ is tiny, the bounds stay tight, and almost every distance is skipped. **The result is exactly the same as Lloyd's**, step for step. Only the work changes.

### 3.3 Elkan vs Hamerly

| | Elkan (2003) | Hamerly (2010) |
|---|---|---|
| Lower bounds kept | One per point per center: n × K | One per point: distance to the second-closest center |
| Memory | O(n·K) extra | O(n) extra |
| Pruning power | Stronger (per-center tests) | Weaker but cheaper |
| Best for | Moderate K, memory available | Small K, or memory-limited |

scikit-learn offers `algorithm="elkan"` (and `"lloyd"`, its default).

### 3.4 When pruning does not help

- **High dimensions.** Part 2 showed distances concentrate: most points are nearly equally far from many centers, so "half the center gap" is rarely larger than the point's distance to its own center. The tests fail and you pay for bookkeeping too.
- **Overlapping clusters.** Many points sit near boundaries, exactly where the tests fail.
- **Large K with Elkan.** n × K lower bounds may not fit in memory.

> **Interview question: "How does Elkan's algorithm speed up K-means without changing the result?"**
>
> **Model answer:** "It uses the triangle inequality to skip distance computations that cannot change the assignment. The key fact: if a point's distance to its own center is at most half the distance between its center and another center, the other center cannot be closer. Proof: d(x, B) ≥ d(A, B) − d(x, A) ≥ 2d(x, A) − d(x, A). To avoid recomputing d(x, A), it keeps an upper bound on the distance to the own center and lower bounds to other centers, and when centers move by δ, it loosens the bounds by δ, again by the triangle inequality. A distance is computed only when a test fails. Since centers barely move after the first iterations, most computations are skipped, and the assignments are identical to Lloyd's. Elkan stores n × K lower bounds; Hamerly stores just one per point, using less memory with less pruning. It helps little in high dimensions or with heavily overlapping clusters, because the tests rarely pass."

---

## 4. Computing all distances at once: the matrix trick

### 4.1 The expansion

Expand the squared distance:

$$\lVert x - c\rVert^2 = \lVert x\rVert^2 - 2\,x\cdot c + \lVert c\rVert^2$$

- ‖x‖² for every point: computed **once**, ever.
- ‖c‖² for every center: computed once per iteration (only K of them).
- x · c for **all** n × K pairs at once: that is the matrix product **X · Cᵀ**.

![Figure 5](assets/05_scale_production/figure_5.png)

### 4.2 Why this is much faster, even though the arithmetic is the same

The number of multiply-adds is still about n·K·d. But a single large matrix multiplication (GEMM) is the most heavily optimized operation in numerical computing: libraries (BLAS on CPUs, cuBLAS on GPUs) block the matrices to reuse data in fast cache memory and use vector instructions. A Python loop over points, or even a loop computing one distance at a time, gets none of that. This is how FAISS and GPU K-means implementations work, and why K-means on GPUs is natural: it is mostly one big matrix multiply per iteration, plus an argmin per row.

Practical detail: the full n × K distance matrix may not fit in memory, so implementations process points in **chunks** (for example, a few thousand rows at a time), keeping only each row's minimum.

### 4.3 The precision trap

The expansion subtracts large numbers to get a small one. When values are large and the point is close to its center, the result can lose all its digits. This is called **catastrophic cancellation**.

**Worked example in float32** (about 7 significant digits; near 10⁸ the gap between representable numbers is 8). Let x = 10,000.5 and c = 10,000.0, so the true squared distance is 0.25.

- ‖x‖² = 100,010,000.25 → stored as **100,010,000** (the .25 is below the spacing of 8)
- 2·x·c = 200,010,000 → stored exactly
- ‖c‖² = 100,000,000 → stored exactly
- Result: 100,010,000 − 200,010,000 + 100,000,000 = **0**, instead of 0.25.

With other values the result can even come out **negative**, and the nearest center can be chosen wrongly among nearly tied candidates.

**Fixes:**

1. **Center the data first** (subtract the overall mean). Norms become small, so far less precision is lost. This is the most important fix, and scikit-learn does it.
2. **Clamp** negative results to 0.
3. **Recompute the exact distance** (x − c)² for the winning center, and in float64 when final costs matter.
4. Use float64 when d is small and speed is not critical.

> **Interview question: "How would you compute K-means distances efficiently on a GPU? Any pitfalls?"**
>
> **Model answer:** "Expand the squared distance into ‖x‖² − 2x·c + ‖c‖². The point norms are computed once, the center norms once per iteration, and the cross terms for all point-center pairs form a single matrix product X·Cᵀ, which BLAS or cuBLAS executes extremely efficiently. Then take the argmin per row, processing rows in chunks so the n × K matrix never has to fit in memory at once. The pitfall is numerical: in float32 the expansion subtracts large numbers to get a small one, so when norms are large and a point is close to a center, the result can be zero or negative. For example, x = 10,000.5 and c = 10,000 gives 0 in float32 instead of 0.25. I would center the data before clustering, clamp negatives to zero, and recompute the exact distance to the winning center when precision matters."

---

## 5. Training on a sample, and very large K

### 5.1 Train on a sample, assign everyone once

Centers are averages, and averages are well estimated from samples. So a common production pattern is:

1. Fit K-means on a random **sample**, sized in proportion to K (a fixed number of points per centroid, not a fixed fraction of n).
2. Make **one pass** over all n points to assign each to its nearest center.

For reference, FAISS warns when there are fewer than 39 training points per centroid and, by default, subsamples to at most 256 per centroid. The logic: each center needs enough points to estimate its mean, and beyond a few hundred, more points barely move it.

Caveat: a uniform sample can miss **small** clusters entirely. If rare segments matter, use stratified or importance sampling, or verify on the full data that no region is badly served (large distances to all centers).

### 5.2 When K itself is huge

With K = 100,000 centers (common for vector quantization in search indexes), even assigning **one** point means comparing it with 100,000 centers. The assignment step is itself a nearest-neighbor search problem:

- **Hierarchical K-means:** cluster into √K groups first, then K-means within each group. A point is compared with √K top-level centers and then √K centers inside its group: about 2√K comparisons instead of K. The price: a point near a top-level boundary may end up in a slightly suboptimal leaf.
- **Approximate nearest-neighbor (ANN) index over the centers:** build an index on the K centers and query it for each point. Approximate answers introduce small assignment errors.

### 5.3 Reduce d

PCA to a smaller number of dimensions reduces the cost of every distance and also removes noise dimensions (Part 2). Part 6 shows K-means and PCA are closely related, which is why "PCA, then K-means" is a principled pipeline and not just a hack.

---

## 6. Distributed K-means

### 6.1 The key observation

The update step needs, for each cluster, only two things: **the sum of its assigned points and their count**. Sums and counts are **additive**: you can compute them separately on different machines and add the results. That makes K-means a natural fit for map-reduce.

### 6.2 One iteration

1. **Broadcast:** the driver sends the current K centers to every worker (K·d numbers).
2. **Map (on each worker, over its own shard of points):** assign each point to its nearest center; accumulate, per center, the sum of points, the count and (optionally) the sum of squared distances.
3. **Reduce:** add the per-center sums and counts across workers.
4. **Update (on the driver):** new center = total sum / total count. Check for convergence; repeat.

**Worked example** (using the Part 1 example at the start of iteration 3, centers A = 1.5, B = 7.25), with the six points split across two workers:

![Figure 6](assets/05_scale_production/figure_6.png)

- Worker 1 has {1, 2, 7}: A gets {1, 2} → (sum 3, count 2); B gets {7} → (sum 7, count 1).
- Worker 2 has {4, 8, 10}: 4 is 2.5 from A and 3.25 from B, so A gets {4} → (4, 1); B gets {8, 10} → (18, 2).
- Reduce: A → (7, 3), new center 7/3 = **2.33**. B → (25, 3), new center 25/3 = **8.33**.

These are exactly the centers Part 1 computed on one machine. Distributed K-means gives **the same answer** as single-machine Lloyd; only the bookkeeping is split.

### 6.3 Why it scales

Each worker sends K·(d + 1) numbers per iteration, **regardless of how many points it holds**. The data never moves; only small summaries do. Communication per iteration is O(workers × K × d), compared with the O(n·K·d) computation done in parallel.

### 6.4 Practical issues to mention

- **Initialization:** k-means++ needs K sequential passes, so distributed systems use **k-means||** (Part 3). Spark MLlib uses it by default.
- **Iterations are expensive:** each one is a distributed job. Cap iterations (Spark's default maxIter is 20) and warm-start from the previous model when retraining.
- **Stragglers and skew:** an iteration waits for the slowest worker. Balance partitions.
- **Empty clusters:** detect them on the driver (count = 0) and relocate (Part 3).
- **Aggregation:** with many workers, partial sums are combined in a tree (Spark's `treeAggregate`) so the driver is not flooded.

> **Interview question: "How would you implement K-means on Spark for a billion points?"**
>
> **Model answer:** "The key is that the update step only needs per-cluster sums and counts, which are additive. Each iteration, the driver broadcasts the K centers; each worker assigns its shard's points to the nearest center and accumulates a sum vector and a count per center; these are combined with a tree aggregation; and the driver divides to get the new centers. The result is identical to single-machine Lloyd, and each worker sends only K·(d + 1) numbers per iteration, independent of how many points it holds. I would initialize with k-means|| rather than k-means++, since k-means++ needs K sequential passes. I would also fit on a sample sized per centroid if possible, then assign all points in one pass, reduce dimension with PCA if d is large, cap iterations and warm-start from the previous model when retraining, and handle empty clusters on the driver."

---

## 7. Streaming data and compact summaries

### 7.1 Online updates with forgetting

Covered in Section 2.6: a fixed learning rate (decay factor or half-life) lets centers follow drift. Choose the half-life from the business rhythm. A segmentation that should reflect "the last few weeks" needs a half-life of days, not months.

### 7.2 Clustering features: a cluster in three numbers

BIRCH (Zhang et al., 1996) summarizes a group of points by its **clustering feature**:

$$\text{CF} = (N,\; LS,\; SS) \quad\text{with } LS = \sum x_i,\; SS = \sum \lVert x_i\rVert^2$$

From these three quantities alone you can recover:

- the mean: **LS / N**
- the within-group sum of squares: **SS − ‖LS‖² / N**

**Check with {1, 2, 4}:** N = 3, LS = 7, SS = 1 + 4 + 16 = 21. Mean = 7/3 ≈ 2.33. WCSS = 21 − 49/3 = 4.67, exactly Part 1's value.

Two groups merge by **adding** their CFs. So you can summarize a stream in many small CFs, merge them as needed, and run K-means on the summaries (weighted by N) at any time without revisiting the raw data. It is the same additivity that makes distributed K-means work.

### 7.3 Coresets

A **coreset** is a small, weighted subset of points whose K-means cost approximates the full data's cost **for every possible set of centers**, within a small factor. Cluster the coreset and you approximately cluster the data. For streams, StreamKM++ builds coresets in a "merge and reduce" tree: summarize each chunk, then repeatedly merge pairs of summaries and shrink them again.

### 7.4 New behavior

If many incoming points are far from every center, a new group may be forming. Track the fraction of "far" points; when it grows, create a new center from them or retrain.

> **Interview question: "How would you cluster a stream that changes over time?"**
>
> **Model answer:** "Standard mini-batch K-means uses a 1/count learning rate, which averages everything ever seen, so it adapts more and more slowly. If behavior shifts after 1,000 points, the center is only halfway to the new location after 2,000 and needs about 10,000 points to get 90% of the way. I would use online updates with a fixed learning rate, or a decay factor or half-life as in Spark's StreamingKMeans, chosen from how fast the business wants old behavior forgotten. For heavier pipelines, I would keep compact additive summaries such as BIRCH clustering features (count, linear sum, sum of squares), from which means and within-cluster costs can be recomputed and merged, or coresets that approximate the full cost. I would also monitor the share of points far from every center to detect new segments and trigger retraining."

---

## 8. Production: serving, consistent IDs, monitoring

![Figure 7](assets/05_scale_production/figure_7.png)

### 8.1 Serving

Serving a K-means model is simple: assign a new point to its nearest center, O(K·d). But the model is more than the centers. **Version together:** the preprocessing (log transforms, the scaler's means and standard deviations, feature list and order), the centers, and the mapping from cluster numbers to business names. A model served with a different scaler from the one it was trained with assigns points to the wrong clusters silently.

### 8.2 Keeping cluster IDs consistent across retrains

Cluster numbers are arbitrary (Part 1, label switching). After a weekly retrain, "cluster 2" may now be what was "cluster C" last week. Downstream dashboards, campaigns and models that rely on IDs break silently.

![Figure 8](assets/05_scale_production/figure_8.png)

**Option 1: warm start.** Initialize this week's run from last week's centers. IDs stay aligned automatically, and convergence is faster (fewer iterations). The risk: K-means starts in last week's local optimum and may not reorganize when the structure has genuinely changed.

**Option 2: train fresh, then match.** Compute distances between every new center and every old center, and find the one-to-one matching with the smallest total distance (the **Hungarian algorithm** solves this exactly).

Worked example:

| | old A | old B | old C |
|---|---|---|---|
| **new 1** | 0.2 | 5.0 | 4.1 |
| **new 2** | 4.8 | 3.9 | 0.3 |
| **new 3** | 5.2 | 0.6 | 3.8 |

Best matching: new 1 → A, new 2 → C, new 3 → B, total distance 0.2 + 0.3 + 0.6 = 1.1. Any other pairing costs more. In the matched pairs, IDs carry over. A new center whose best match is still far away is a **new segment**; an old center with no close match has **retired**. Set a distance threshold for "close".

**Report a transition matrix**: how many users moved from each old segment to each new one. Teams care about who changed segment far more than about the cost J.

### 8.3 Monitoring

What to track between retrains, and what each signal means:

| Signal | What it detects |
|---|---|
| Distribution of distance to the assigned center | New data fits the model worse; drift or new behavior (watch the tail, not just the mean) |
| Share of points per cluster | Population shift between segments |
| Fraction of points beyond a distance threshold | Points that fit no cluster: a new segment, or data issues |
| Center movement between retrains | How much the structure itself changed |
| Input feature distributions | Upstream data problems (a changed unit, a broken pipeline) |
| The downstream metric | Whether the segments still do their job |

For cluster shares, a common summary is the **Population Stability Index (PSI)**:

$$\text{PSI} = \sum_{k} (a_k - e_k)\,\ln\frac{a_k}{e_k}$$

where e_k is cluster k's share at training time and a_k its current share. **Worked example:** training shares 40%, 35%, 25%; current shares 30%, 35%, 35%.

- Cluster 1: (0.30 − 0.40) × ln(0.30/0.40) = (−0.10) × (−0.288) = 0.029
- Cluster 2: 0
- Cluster 3: (0.35 − 0.25) × ln(0.35/0.25) = 0.10 × 0.336 = 0.034
- PSI ≈ **0.063**

A widely used industry rule of thumb: below 0.1 is a small shift, 0.1 to 0.25 is moderate, above 0.25 is large and calls for investigation or retraining.

> **Interview question: "You retrain a customer segmentation weekly. Segment 3 this week isn't segment 3 last week. How do you handle this, and how do you monitor the model?"**
>
> **Model answer:** "Cluster IDs are arbitrary, so I need to align them. One option is to warm-start each retrain from last week's centers, which keeps IDs aligned and converges faster, but can lock in last week's structure. The other is to train fresh and match new centers to old ones with the Hungarian algorithm on the center distance matrix, carrying IDs over for close matches, and flagging unmatched new centers as new segments and unmatched old ones as retired. I would publish a transition matrix of how many customers moved between segments, since that is what downstream teams care about.
>
> For monitoring, I would version the preprocessing and centers together, and track: the distribution of distance to the assigned center, especially its tail; cluster shares, summarized with PSI; the fraction of points far from every center; center movement between retrains; input feature distributions; and the downstream metric the segments drive. I would retrain on a schedule, plus on thresholds such as PSI above about 0.25 or a rising share of poorly fitting points."

---

## 9. The scenario question

> **Interview question: "Cluster 1 billion users with 256-dimensional embeddings into 10,000 segments, refreshed nightly. Walk me through your design."**
>
> **Model answer (structure it by the levers):**
>
> "First the arithmetic: one Lloyd iteration is about n·K·d = 10⁹ × 10⁴ × 256 ≈ 2.6 × 10¹⁵ operations, so a naive approach is out.
>
> **n:** I would fit centers on a sample of a few hundred points per centroid, a few million points in total, then do a single assignment pass over all users. If rare segments matter, I would stratify the sample.
>
> **d:** reduce 256 dimensions with PCA, after centering, which also helps numerically.
>
> **Compute:** run distance computations as matrix multiplies on GPUs, in chunks, with the ‖x‖² − 2x·c + ‖c‖² expansion, clamping negatives and recomputing exact distances for winners.
>
> **K:** for the full assignment pass, 10,000 centers per user is expensive, so I would use a two-level (hierarchical) quantizer or an ANN index over the centers, accepting slight approximation.
>
> **T:** warm-start each nightly run from yesterday's centers so it converges in few iterations; use k-means|| if training from scratch on a cluster.
>
> **Distribution:** if training itself is distributed, use the sum-and-count map-reduce, so only K·d numbers move per worker per iteration.
>
> **Production:** version the preprocessing and centers, align IDs with yesterday's model (warm start or Hungarian matching), publish segment transitions, and monitor distance distributions, segment shares with PSI, and the downstream metric."

---

## 10. Summary

| Technique | Attacks | Same result as Lloyd? | Main caveat |
|---|---|---|---|
| Mini-batch (η = 1/count) | n | No (slightly worse, noisy) | Can't follow drift; no natural stop |
| Fixed learning rate / decay | drift | No | Never fully settles |
| Elkan / Hamerly bounds | K | **Yes, exactly** | Weak in high d; Elkan memory O(nK) |
| GEMM expansion on GPU | constant factor | Yes (up to rounding) | Cancellation in float32: center the data |
| Sample, then assign once | n | Approximately | May miss small clusters |
| Hierarchical / ANN over centers | K | Approximately | Boundary points may be misassigned |
| PCA first | d | Approximately | Can drop low-variance cluster structure |
| Map-reduce with sums and counts | machines | **Yes, exactly** | Iterations are expensive jobs; use k-means\|\| |
| BIRCH CF / coresets | streams, memory | Approximately | Summary quality bounds accuracy |
| Warm start / Hungarian matching | ID consistency | — | Warm start can lock in old structure |

---

## 11. Self-check before Part 6

1. Name the five levers in the cost formula and one technique for each. [1]
2. Compute the running mean of 2, 6, 10 using the update formula, step by step. [2.2]
3. Show that mini-batch K-means' update is an SGD step. What is the learning rate, and why that one? [2.4]
4. A center has absorbed 4,000 points at value 0; then all new points are at 20. Using 1/count, where is it after 4,000 more points? How many total points until it reaches 18? [2.6]
5. With a fixed η = 0.05, roughly how many points to close half the gap? [2.6]
6. Prove that if d(x, A) ≤ ½ d(A, B), then B is not closer to x than A. [3.1]
7. Center A moves by 0.3 and center B by 0.5. How do x's upper bound (own center A) and its lower bound to B change? [3.2]
8. Why does Elkan's algorithm give exactly the same answer as Lloyd's? [3.2]
9. Why can ‖x‖² − 2x·c + ‖c‖² come out negative, and what are two fixes? [4.3]
10. Two workers report for center A: (sum 12, count 4) and (sum 18, count 2). What is the new center? [6.2]
11. Using clustering features, compute the mean and WCSS of {2, 4, 9}. [7.2]
12. Training shares 50%, 50%; current 60%, 40%. Compute PSI. [8.3]

<details>
<summary>Answers to the numeric ones</summary>

- **Q2.** μ₁ = 2; μ₂ = 2 + ½(6 − 2) = 4; μ₃ = 4 + ⅓(10 − 4) = 6. Check: (2 + 6 + 10)/3 = 6.
- **Q4.** After 8,000 total points: 20 × 4,000/8,000 = **10**. To reach 18: (t − 4,000)/t = 0.9, so t = **40,000** total points.
- **Q5.** ln 2 / 0.05 ≈ **14 points**.
- **Q7.** Upper bound grows by 0.3: u ← u + 0.3. Lower bound to B shrinks by 0.5: l ← l − 0.5.
- **Q10.** (12 + 18) / (4 + 2) = 30/6 = **5**.
- **Q11.** N = 3, LS = 15, SS = 4 + 16 + 81 = 101. Mean = 5. WCSS = 101 − 225/3 = 101 − 75 = **26**. Check: (2−5)² + (4−5)² + (9−5)² = 9 + 1 + 16 = 26.
- **Q12.** (0.6 − 0.5) ln(0.6/0.5) + (0.4 − 0.5) ln(0.4/0.5) = 0.1 × 0.182 + (−0.1) × (−0.223) = 0.018 + 0.022 ≈ **0.041**.

</details>

---

**Next: Part 6, Relatives and equivalences.** The exact derivation of K-means as the zero-variance limit of a Gaussian mixture, why K-means' centers are biased when clusters overlap, K-means as a relaxed PCA, Ward's method as greedy K-means, K-medoids, kernel K-means and spectral clustering, Bregman divergences, and vector quantization.