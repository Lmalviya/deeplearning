# K-Means, Part 6: Relatives and Equivalences

> **How to read this.** Interviewers at big companies love "when are these two methods the same?" questions, because you cannot answer them by memorizing; you have to know what each method is made of. This part builds every relationship from a derivation or a small hand calculation, with a picture.
>
> **Part 6 covers:** a map of K-means' relatives, the exact derivation of K-means as a limit of a Gaussian mixture (your original question), what happens to the boundary when GMM's weights or variances differ, why K-means' centers are biased when clusters overlap, K-means as a relaxed PCA, Ward's method as greedy K-means, K-medoids, kernel K-means and spectral clustering, Bregman divergences (which distances keep the mean as the center), spherical and fuzzy K-means, and vector quantization.
>
> **Prerequisite:** Part 1 (objective, mean as center, pair view), Part 2 (assumptions and the GMM paragraph), Part 4 (Ward appears in the elbow table).

---

## 1. The family map

K-means is built from three ingredients: **a center that is the mean**, **squared Euclidean distance**, and **hard assignment** (each point to one cluster). Every relative changes one or more ingredients. Turn the ingredient back, and you get K-means again.

![Figure 1](assets/06_relatives_equivalences/figure_1.png)

Keep this picture in mind: for any "how is X related to K-means?" question, first say **which ingredient X changes**, then **what condition turns it back**.

---

## 2. K-means and GMM: exactly when are they the same?

### 2.1 What a GMM is (built from scratch)

A Gaussian Mixture Model describes data as coming from K bell-shaped clouds. Cluster k has:

- a **center** μₖ,
- a **covariance** Σₖ (its size, shape and orientation: round, stretched, tilted),
- a **weight** πₖ (its share of the data; the weights add up to 1).

To generate a point: pick cluster k with probability πₖ, then draw the point from a Gaussian around μₖ with covariance Σₖ.

To cluster a point, ask the reverse question with Bayes' rule: **given x, how likely is it that cluster k generated it?** This is the **responsibility**:

$$\gamma_k(x) = \frac{\pi_k\,\mathcal{N}(x \mid \mu_k, \Sigma_k)}{\sum_j \pi_j\,\mathcal{N}(x \mid \mu_j, \Sigma_j)}$$

It is a share between 0 and 1, and the shares of all clusters add up to 1. A point midway between two clusters might get 0.5 and 0.5: a **soft** assignment.

GMM is fitted with the **EM algorithm**, which alternates two steps, just like Lloyd:

1. **E-step:** with the parameters fixed, compute every point's responsibilities.
2. **M-step:** with responsibilities fixed, re-estimate each cluster: its center is the **responsibility-weighted mean** of all points, its covariance the weighted spread, its weight the average responsibility.

Notice the shape: "assign (softly), then update (by weighted averages)". That already looks like K-means. Now make it exactly K-means.

### 2.2 Restrict the GMM step by step

**Restriction 1: every cluster is round with the same, fixed spread:** Σₖ = σ²I for all k. The Gaussian density then depends on x only through the squared distance:

$$\mathcal{N}(x\mid\mu_k,\sigma^2 I) \propto \exp\!\left(-\frac{\lVert x-\mu_k\rVert^2}{2\sigma^2}\right)$$

**Restriction 2: equal weights:** πₖ = 1/K. The weights cancel in the responsibility. What is left:

$$\gamma_k(x) = \frac{\exp\left(-\lVert x-\mu_k\rVert^2 / 2\sigma^2\right)}{\sum_j \exp\left(-\lVert x-\mu_j\rVert^2 / 2\sigma^2\right)}$$

This is a **softmax over negative squared distances**, with a "temperature" 2σ². The closer center gets the larger share, and σ² controls how decisive the choice is.

**Restriction 3: let σ² → 0.** Dividing distances by a smaller and smaller σ² magnifies every difference. The nearest center's term dominates all others completely, so its responsibility goes to 1 and every other goes to 0. **The softmax becomes an argmax: assign each point to its nearest center.** That is K-means' assignment step.

Then the M-step for the centers, with responsibilities that are only 0 or 1, is the plain average of the points assigned to each center. That is K-means' update step.

> **Result: K-means is EM on a Gaussian mixture with equal round covariances σ²I, equal weights 1/K, in the limit σ² → 0.** (Bishop, *Pattern Recognition and Machine Learning*, §9.3.2.)

### 2.3 Watching the softmax harden (hand calculation)

Use Part 1's final centers: A = 2.33, B = 8.33. Take the point x = 4.

Squared distances: to A, (4 − 2.33)² = 2.78; to B, (4 − 8.33)² = 18.78. The difference is 16. With equal weights, the responsibility for A is:

$$\gamma_A(4) = \frac{1}{1 + \exp(-16 / 2\sigma^2)}$$

| σ² | exp(−16 / 2σ²) | γ_A(4) | In words |
|---|---|---|---|
| 16 | exp(−0.5) = 0.607 | **0.62** | leaning toward A |
| 4 | exp(−2) = 0.135 | **0.88** | mostly A |
| 1 | exp(−8) = 0.0003 | **0.9997** | essentially A |
| → 0 | → 0 | **1** | K-means: entirely A |

![Figure 2](assets/06_relatives_equivalences/figure_2.png)

*The responsibility for A along the whole line. Large σ²: a gentle slope, points share between clusters. As σ² shrinks, the slope steepens into a step at the midpoint 5.33, which is exactly the K-means boundary.*

### 2.4 Undo restriction 2: unequal weights move the boundary

Two round clusters in 1D with the same σ², centers m₁ < m₂ and weights π₁, π₂. The boundary is where both clusters are equally likely: π₁·N(x | m₁) = π₂·N(x | m₂). Take logs and solve (the squared terms in x cancel because the variances are equal):

$$x^{*} = \frac{m_1 + m_2}{2} + \frac{\sigma^2 \ln(\pi_1 / \pi_2)}{m_2 - m_1}$$

The first term is the K-means midpoint. The second term **pushes the boundary away from the bigger cluster**, giving it more territory.

**Worked example:** m₁ = 0, m₂ = 10, weights 0.8 and 0.2, so ln(0.8/0.2) = ln 4 = 1.39.

- σ² = 4: shift = 4 × 1.39 / 10 = 0.55, boundary at **5.55**.
- σ² = 0.5: shift = 0.07, boundary at **5.07**.
- σ² → 0: shift → 0, boundary at **5.00**: K-means.

![Figure 3](assets/06_relatives_equivalences/figure_3.png)

**This is the precise reason K-means ignores cluster size** (Part 2, Section 3): the size term is multiplied by σ², and K-means is the σ² → 0 limit. In K-means, size has no say in the boundary at all.

### 2.5 Undo restriction 1: unequal variances curve the boundary

Now give the two clusters different spreads: a narrow cluster (mean 0, σ = 1) and a wide one (mean 4, σ = 3), equal weights. Setting the two log-densities equal (the variance appears in both the exponent and the normalizing constant):

$$-\frac{x^2}{2} - \ln 1 = -\frac{(x-4)^2}{18} - \ln 3$$

Multiply by 18 and collect terms: 8x² + 8x − 35.78 = 0, so **x = 1.67 or x = −2.67**.

There are **two** boundaries. The narrow cluster owns only the interval [−2.67, 1.67], and the wide cluster wins on **both** sides of it, even far to the left, where the narrow cluster's center is closer.

![Figure 4](assets/06_relatives_equivalences/figure_4.png)

Why: a point at x = −4 is 4 standard deviations from the narrow cluster (very unlikely) but only 8/3 ≈ 2.7 standard deviations from the wide one (more plausible). K-means, measuring raw distance, puts a single boundary at 2 and gives everything left of it to the narrow cluster. Different variances give **curved (quadratic) boundaries** that K-means cannot represent.

**Shared but non-round covariance** (the same tilted ellipse for every cluster) is a middle case. The boundaries stay straight, but distance must be measured with the Mahalanobis distance. Equivalently: **whiten the data with that shared covariance, and K-means is correct again.** This is the Part 2 fix for stretched clusters, now with its justification.

### 2.6 Summary: when do K-means and GMM agree?

| GMM setting | Boundary shape | Same partition as K-means? |
|---|---|---|
| Σₖ = σ²I, equal π, σ² → 0 | Midpoint hyperplanes | **Exactly** (this is K-means) |
| Σₖ = σ²I, equal π, finite σ² | Same hyperplanes, soft memberships | **Same hard labels** (argmax of a softmax over distances is the nearest center), different soft shares |
| Σₖ = σ²I, unequal π | Hyperplanes shifted by σ² ln(πⱼ/πₖ)/distance | Approximately, when σ² is small relative to the squared distance between centers |
| Shared full Σ | Hyperplanes in Mahalanobis distance | Yes, after whitening with Σ |
| Different Σₖ | Curved (quadratic) | No |

Notice the second row: with equal round covariances and equal weights, a fitted GMM's **hard labels** (each point's most likely cluster) are nearest-center labels for whatever centers it finds. The centers themselves can still differ slightly from K-means' (Section 3 explains why), so in practice the partitions are the same when clusters are well separated, and close otherwise.

### 2.7 Why use K-means at all, then?

- **Fewer parameters.** A full-covariance GMM needs K·d(d+1)/2 covariance numbers. With d = 100 and K = 20, that is about 100,000 numbers to estimate, unstable without lots of data.
- **No collapse.** A GMM's likelihood can blow up to infinity: put one component exactly on a single point and shrink its variance toward zero. GMMs need regularization (a small floor added to every variance) to avoid this. K-means has no variance to collapse.
- **Speed and simplicity**, and it is the standard initialization for GMM.

> **Interview question: "When do K-means and GMM give the same result?"**
>
> **Model answer:** "K-means is a special case of EM for a Gaussian mixture. If every component has the same round covariance σ²I and equal weights 1/K, the E-step responsibility becomes a softmax over negative squared distances divided by 2σ². As σ² goes to zero, that softmax becomes an argmax, so each point is assigned to its nearest center, which is the K-means assignment step, and the M-step with 0/1 responsibilities is just the cluster mean, which is the update step. So K-means is the zero-variance limit of a GMM with equal spherical covariances and equal weights.
>
> In practice they give the same partition when the clusters really are round, of similar spread and similar size, and well separated, because then the responsibilities are already near 0 or 1. They differ when weights differ, because GMM shifts the boundary away from the larger cluster by σ² log(πⱼ/πₖ) divided by the center distance, and K-means has no such term; or when covariances differ, because GMM's boundaries become curved. With a shared non-spherical covariance, whitening the data makes K-means correct again. I would still choose K-means when d is high or data is limited, since a full-covariance GMM has many parameters and its likelihood can degenerate if a component collapses onto a point."

---

## 3. Why K-means' centers are biased when clusters overlap

### 3.1 Two different questions

There are two ways to fit a mixture:

- **Mixture likelihood (what EM for a GMM maximizes):** each point's cluster is uncertain and averaged over. Points in the overlap region count partly for each cluster.
- **Classification likelihood (what K-means maximizes, in the limit):** each point is **forced into one cluster**, and the labels are optimized together with the centers.

These give different centers when clusters overlap.

### 3.2 The truncation effect

Take two groups with the same spread σ = 1 at −1 and +1. K-means puts the boundary at 0, by symmetry. The right cluster's center becomes the mean of **all points greater than 0**. That set:

- **loses** the right group's left tail (its points below 0), which pulls the mean **right**;
- **gains** the left group's right tail (its points above 0), which sit near 0 and pull the mean **left**, but less.

Net effect: the center is pushed **outward**, away from the other cluster.

![Figure 5](assets/06_relatives_equivalences/figure_5.png)

### 3.3 The exact numbers (formula, no simulation)

For a normal variable with mean μ and σ = 1, the average of x over the region x > 0, weighted by density, is μ·Φ(μ) + φ(μ), where Φ is the standard normal cumulative distribution and φ its density. Using this for the two groups at ±m and dividing by the probability of x > 0 (which is ½ by symmetry) gives K-means' limiting center:

| True means at ±m | K-means center (infinite data) | Bias |
|---|---|---|
| m = 0 (one single group) | **0.80** | centers at ±0.80 even though there is one group |
| m = 1 | **1.17** | 17% too far out |
| m = 2 | **2.02** | about 1% |
| m = 3 | ≈ 3.00 | negligible |

The first row is a nice interview fact: give K-means one Gaussian with σ = 1 and ask for K = 2, and it returns centers at ±√(2/π) ≈ ±0.80, the means of the two half-Gaussians.

### 3.4 What K-means is consistent for

More data does not remove this bias; it is a property of the target, not of sample size. Pollard (1981) showed that, as n grows, K-means' optimal centers converge to the **optimal quantizer** of the true distribution: the K points that minimize the expected squared distance to the nearest one. That is the right target for compression. It equals the true mixture means only when clusters do not overlap. If you want the generating means of overlapping groups, fit a GMM.

> **Interview question: "If K-means is a limit of EM, does it estimate the Gaussian means correctly?"**
>
> **Model answer:** "Not when clusters overlap. EM for a GMM maximizes the mixture likelihood, where each point's membership is uncertain. K-means maximizes the classification likelihood: it forces each point into one cluster and optimizes labels jointly with the centers. With overlap, each K-means cluster is a truncated sample: it loses its own tail beyond the boundary and gains the neighbor's tail, which sits near the boundary. The net effect pushes centers apart. For two unit-variance Gaussians at ±1, K-means' centers converge to about ±1.17, and for a single Gaussian with K = 2 it returns ±0.80. The bias does not shrink with more data. K-means is consistent for the optimal quantizer of the distribution, not for the mixture means; those agree only when clusters are well separated."

---

## 4. K-means and PCA

### 4.1 Both are "approximate the data with K pieces"

Write the data as a matrix X (n rows, one per point). K-means approximates every point by its center. In matrix form:

$$X \approx Z\,M$$

where M (K × d) holds the centers, and Z (n × K) has one row per point with a single 1 in the column of its cluster and 0 elsewhere. Z·M simply copies each point's center into its row. K-means minimizes the squared error ‖X − ZM‖², with Z restricted to one-hot rows.

**Relax the restriction**: let the rows of Z be **any** real numbers (with rank K). Minimizing the same squared error is now the low-rank approximation problem that **PCA** (truncated SVD) solves.

![Figure 6](assets/06_relatives_equivalences/figure_6.png)

*Left: same objective, different constraint on Z. Right: the caveat from Section 4.4.*

So **PCA is K-means with the "one cluster per point" rule relaxed** (Ding and He, 2004 made this precise for the centered problem). Because relaxing a constraint can only lower the minimum, PCA gives a **lower bound** on what K-means can achieve.

### 4.2 The lower bound, with an intuitive proof

> **The best possible K-means cost is at least the sum of the smallest eigenvalues of the scatter matrix, all except the top K − 1.**

Proof in three steps:

1. K centers lie in a flat space (an affine subspace) of at most K − 1 dimensions: two points span a line, three a plane, and so on.
2. Each point's distance to its center is at least its distance to that flat space (the center is one point in it). So J ≥ the total squared distance from the points to **some** (K − 1)-dimensional flat space.
3. The flat space of that dimension that is closest to the data, in total squared distance, is the one PCA finds: through the mean, along the top K − 1 principal directions. Its total squared distance equals the sum of the remaining eigenvalues of the scatter matrix S = Σ(xᵢ − x̄)(xᵢ − x̄)ᵀ.

**Worked example** (Part 1's rectangle: (0,0), (0,1), (10,0), (10,1), K = 2):

- Scatter along x: values 0, 0, 10, 10 around mean 5 → 4 × 25 = 100. Along y: 0, 1, 0, 1 around 0.5 → 4 × 0.25 = 1. No covariance, so the eigenvalues are **100 and 1**.
- For K = 2, the bound drops the top K − 1 = 1 eigenvalue: **J ≥ 1**.
- Part 1 found the best clustering (left pair, right pair) has **J = 1**. The bound is exactly tight here.

### 4.3 Practical consequences

- **The centers live near the top principal components.** For K clusters, the top K − 1 principal directions capture most of the between-cluster spread. So projecting to roughly K − 1 (or somewhat more) components before K-means loses little of the objective and removes noise dimensions (Part 2, Section 9).
- **For K = 2, the first principal component gives a natural split**: the sign of each point's score on PC1 (after centering) is a good approximate 2-cluster answer, and a good initialization.

### 4.4 The caveat

PCA keeps directions of **largest variance**, and the cluster-separating direction is not always one of them. Two long, thin, parallel groups (Figure 6, right) have most of their variance along their length, so PC1 points along them, and the separation lies along PC2. Keep only PC1 and the groups vanish. Always check how many components you keep, and whether the clusters are still visible.

> **Interview question: "What is the relationship between K-means and PCA?"**
>
> **Model answer:** "Both minimize squared reconstruction error. K-means approximates X as Z times M, where M holds the centers and each row of Z is one-hot, so each point is replaced by its center. If you relax Z to arbitrary real values of rank K, the same least-squares problem is what PCA solves. So PCA is a continuous relaxation of K-means, and it gives a lower bound: since K centers span at most a (K − 1)-dimensional affine space, the optimal K-means cost is at least the sum of all but the top K − 1 eigenvalues of the scatter matrix. Practically, the cluster centers lie close to the top principal subspace, so PCA to around K − 1 or more dimensions before K-means is principled, and for K = 2 the sign of the first PC score is a good split. The caveat: PCA keeps high-variance directions, and clusters can be separated along a low-variance one, like two thin parallel groups, so dropping components can erase them."

---

## 5. Ward's hierarchical clustering: greedy K-means

### 5.1 The idea

Agglomerative clustering starts with every point as its own cluster and merges two at a time. **Ward's method** chooses the merge that **increases the K-means cost J the least**. Merging clusters a and b raises J by

$$\Delta J = \frac{n_a\, n_b}{n_a + n_b}\,\lVert \mu_a - \mu_b \rVert^2$$

So Ward optimizes the same objective as K-means, but greedily, bottom-up, and never undoes a merge.

### 5.2 Worked example: 1, 2, 4, 7, 8, 10

For two single points, ΔJ = ½·(distance)².

1. Cheapest merges: {1, 2} and {7, 8}, each ΔJ = ½ × 1² = **0.5**.
2. Now the clusters are {1, 2} (mean 1.5), {4}, {7, 8} (mean 7.5), {10}. Candidate costs: {1,2}+{4}: (2·1/3) × 2.5² = **4.17**. {7,8}+{10}: (2/3) × 2.5² = **4.17**. {4}+{7,8}: (2/3) × 3.5² = 8.17. Merge the two cheapest.
3. Last merge: {1, 2, 4} (mean 2.33) with {7, 8, 10} (mean 8.33): (3·3/6) × 6² = **54**.

![Figure 7](assets/06_relatives_equivalences/figure_7.png)

Add up: J at K = 2 is 0.5 + 0.5 + 4.17 + 4.17 = **9.33**, and at K = 1 it is 9.33 + 54 = **63.33**. These are exactly the optimal K-means costs from Part 4's elbow table. Here, greedy happened to be optimal.

### 5.3 When they differ

Because merges cannot be undone, an early merge that looked cheapest can block the best K-cluster answer later. So the Ward cut at K is usually close to, but not always equal to, the optimal K-means answer. That gives the standard combination: **cut Ward's tree at K and use those centers to initialize K-means**, which can then only lower J further. Ward also gives you a whole hierarchy (useful when structure is nested, as in Part 4's dataset D) and is deterministic, but costs O(n²) memory.

> **Interview question: "How is Ward's method related to K-means?"**
>
> **Model answer:** "They share the objective, the within-cluster sum of squares. Ward is agglomerative: it starts from singletons and always merges the pair whose union increases that sum the least, which is (nₐn_b / (nₐ + n_b)) times the squared distance between their means. So it is a greedy, bottom-up way of minimizing the K-means cost, and since merges are never undone, cutting it at K gives a good but not always optimal K-means solution. It is deterministic and gives a full hierarchy, but needs O(n²) memory. A common practice is to use Ward's cut at K to initialize K-means."

---

## 6. K-medoids and K-medians (brief recap)

From Part 1: the center must match the distance.

- **K-medians:** absolute (L1) distance, so the best center is the coordinate-wise median. Robust to outliers.
- **K-medoids (PAM):** the center must be an actual data point (the medoid: the point with the smallest total distance to the others in its cluster), and **any** dissimilarity works: Manhattan, Gower for mixed data, edit distance for strings, DTW for time series. PAM improves by trying swaps: replace a medoid with a non-medoid if the total cost drops. Each swap round costs about O(K·(n − K)²), so large data needs CLARA (work on samples) or faster swap algorithms.

**When do they agree with K-means?** Never exactly in general. With squared Euclidean distance on dense, symmetric clusters, the medoid is the data point nearest the mean, so the partitions are usually very similar; they diverge with outliers, skew, or non-Euclidean data.

---

## 7. Kernel K-means and spectral clustering

### 7.1 Intuition: change the space, keep the algorithm

Part 2 showed K-means cannot separate two concentric rings: both rings have the same center. But add one feature, x² + y² (the squared radius), and the rings sit at different heights, separable by a flat cut.

![Figure 8](assets/06_relatives_equivalences/figure_8.png)

**Kernel K-means** does this automatically and implicitly: it runs K-means in a (possibly huge) feature space φ(x), using only a **kernel** k(x, y) = φ(x)·φ(y), never computing φ itself.

### 7.2 Distances without the feature space

The center of cluster C in feature space is the mean of φ over its points. Expanding the squared distance, every term becomes a kernel value:

$$\lVert \phi(x) - \mu_C\rVert^2 = k(x,x) - \frac{2}{|C|}\sum_{y\in C} k(x,y) + \frac{1}{|C|^2}\sum_{y,z\in C} k(y,z)$$

Read it as: "x's self-similarity, minus twice its average similarity to the cluster, plus the cluster's average internal similarity". With the **linear kernel** k(x, y) = x·y, this is exactly ordinary K-means. With a Gaussian (RBF) kernel, clusters can take curved shapes. The cost: the n × n kernel matrix (O(n²) memory), so large data needs approximations (Nyström, random features).

### 7.3 Spectral clustering

1. Build a **similarity graph**: connect each point to its near neighbors, with weights that fall off with distance.
2. Compute a few **eigenvectors of the graph Laplacian**. Each point gets a new short vector (its row in those eigenvectors) that encodes how it is connected, not where it sits.
3. **Run K-means on those rows.**

In the new representation, points that are connected through dense regions (a whole ring, a whole moon) end up close together, so K-means' round, convex clusters work. K-means is literally the last step of spectral clustering.

### 7.4 The equivalence

Dhillon, Guan and Kulis (2004) proved that **weighted kernel K-means and normalized-cut graph partitioning optimize the same objective** (for suitably chosen weights and kernel). Spectral clustering solves a relaxed version of that objective (eigenvectors, the same kind of relaxation as PCA in Section 4) and then rounds back to discrete clusters with K-means. Kernel K-means attacks the same objective iteratively, without eigenvectors.

> **Interview question: "How are kernel K-means and spectral clustering related to K-means?"**
>
> **Model answer:** "Kernel K-means is K-means in a feature space defined by a kernel. The distance from a point to a cluster's center in that space can be written entirely with kernel values, so you never compute the features. With a linear kernel it is exactly K-means; with an RBF kernel it can find curved clusters like rings. Spectral clustering builds a similarity graph, takes eigenvectors of its Laplacian as a new representation where connected regions become compact, and runs K-means on those rows, so K-means is its final step. And the two are formally linked: weighted kernel K-means and normalized cut optimize the same objective, with spectral clustering solving its continuous relaxation and rounding with K-means. Both cost O(n²) memory for the kernel or affinity matrix, so large data needs approximations."

---

## 8. Bregman divergences: which distances keep the mean as the center?

### 8.1 The question

Part 1 said: change the distance, and the mean usually stops being the best center (absolute distance → median). Is squared Euclidean the **only** distance for which the mean is optimal? No, and the full answer is a neat theorem.

### 8.2 What a Bregman divergence is

Pick any strictly convex function φ. The Bregman divergence from x to y is

$$D_\varphi(x, y) = \varphi(x) - \varphi(y) - \langle \nabla\varphi(y),\, x - y\rangle$$

Picture: draw the tangent to φ at y. D_φ(x, y) is **how far φ(x) lies above that tangent**. Because φ is convex it always lies above, so D ≥ 0, with equality only when x = y.

![Figure 9](assets/06_relatives_equivalences/figure_9.png)

Examples:

| φ(x) | D_φ(x, y) | Used for |
|---|---|---|
| ‖x‖² | ‖x − y‖² (squared Euclidean) | K-means |
| xᵀAx (A positive definite) | (x − y)ᵀA(x − y) (squared Mahalanobis) | correlated features |
| Σ xᵢ log xᵢ | Σ xᵢ log(xᵢ/yᵢ) − Σ xᵢ + Σ yᵢ (generalized KL divergence) | clustering probability distributions, e.g. topic mixtures |
| −Σ log xᵢ | Itakura-Saito divergence | speech and audio spectra |

### 8.3 The theorem, with a short proof

> **For any Bregman divergence, the point c that minimizes Σᵢ D_φ(xᵢ, c) is the arithmetic mean x̄.** (Banerjee et al., 2005)

Proof: expand the definition and regroup. For any c,

$$\sum_i D_\varphi(x_i, c) = \sum_i D_\varphi(x_i, \bar{x}) + n\,D_\varphi(\bar{x}, c)$$

(To check: expand both sides with the definition; the cross terms with ∇φ(x̄) vanish because Σ(xᵢ − x̄) = 0.) The first term does not depend on c. The second is never negative and is zero only at c = x̄. So the mean is the unique best center.

**Consequence:** for every Bregman divergence, the K-means algorithm works unchanged: assign to the nearest center **in that divergence**, update to the **plain mean**, and the cost still decreases every step and converges. Each of these corresponds to hard clustering under a different exponential-family distribution (Gaussian for squared Euclidean, Poisson-like for generalized KL, and so on).

**Two cautions:**

- **Argument order matters.** The data point goes in the first slot and the center in the second: D(xᵢ, c). The reverse order does not give the mean.
- **Not Bregman:** plain (unsquared) Euclidean, L1, and cosine distance on unnormalized vectors. For those, the mean is not optimal (geometric median, coordinate-wise median, and normalized mean respectively).

> **Interview question: "Can you change the distance in K-means and keep the mean as the centroid?"**
>
> **Model answer:** "Yes, for any Bregman divergence, D_φ(x, y) = φ(x) − φ(y) − ⟨∇φ(y), x − y⟩ for a strictly convex φ, which is how far φ(x) lies above its tangent at y. The sum of divergences from the points to a center c splits into a constant plus n·D(x̄, c), which is minimized only at the mean. So the same assign-to-nearest, update-to-mean algorithm works and still converges. Squared Euclidean, squared Mahalanobis, generalized KL for probability vectors and Itakura-Saito are all Bregman divergences. Plain Euclidean, L1 and unnormalized cosine are not, so they need different centers: the geometric median, the coordinate-wise median, and the normalized mean."

---

## 9. Spherical K-means and fuzzy C-means

**Spherical K-means** (for text and embeddings). Normalize every vector to length 1. For unit vectors, ‖a − b‖² = 2 − 2·cos(a, b), so "nearest by Euclidean distance" is the same as "most similar by cosine". The center that maximizes the total cosine similarity of its points (subject to length 1) is their **sum (or mean) rescaled to length 1**. So the algorithm is K-means plus one extra step: renormalize the centers after each update. It is equivalent to K-means **if the data is already normalized**, apart from that renormalization.

**Fuzzy C-means.** Each point gets a membership in every cluster:

$$u_{ik} = \frac{1}{\sum_j \left( d_{ik} / d_{ij} \right)^{2/(m-1)}}$$

where d_ik is the distance from point i to center k and m > 1 is the **fuzzifier**. Centers are membership-weighted means (weights u^m). As **m → 1**, the exponent 2/(m − 1) grows without bound, the nearest center's ratio dominates, memberships become 0 or 1, and fuzzy C-means **becomes K-means**. Large m makes memberships more equal.

---

## 10. Vector quantization: the same algorithm, a different goal

Lloyd's algorithm was devised at Bell Labs in 1957 (published in 1982) for **quantizing signals**: represent continuous values with a small **codebook** of K values, minimizing mean squared reconstruction error. That is exactly K-means. In this view:

- the centers are **codewords**, the cluster index is the **code**;
- K is chosen by the **bit budget** (K = 256 means an 8-bit code), not by any "true number of groups";
- whether "real" clusters exist does not matter at all; only reconstruction error does.

**Product quantization** (Jégou et al., 2011) is how billion-scale vector search fits in memory:

![Figure 10](assets/06_relatives_equivalences/figure_10.png)

Split each d = 128 vector into 8 sub-vectors of 16 dimensions. Run K-means with K = 256 separately on each sub-vector position. Each vector is stored as 8 one-byte codes: **8 bytes instead of 512** (128 float32 values). The number of distinct representable vectors is 256⁸ = 2⁶⁴, while only 8 × 256 small codebooks are stored. FAISS and ScaNN build on this.

> **Interview question: "Where is K-means used besides finding customer segments?"**
>
> **Model answer:** "As vector quantization, its original purpose: Lloyd designed it for signal quantization, where centers are codewords and the goal is low reconstruction error, with K set by the bit budget rather than by any true cluster count. Modern examples: color quantization in images, the coarse quantizer in IVF nearest-neighbor indexes, and product quantization, which splits vectors into sub-vectors and runs K-means with 256 codewords on each, so a 128-dimensional float vector is stored in 8 bytes. That is how systems like FAISS and ScaNN search billions of embeddings. Other uses: features for supervised models, such as distances to centers; initializing GMMs; and the final rounding step of spectral clustering."

---

## 11. Summary: the "same when" table

| Method | Ingredient it changes | Becomes K-means when |
|---|---|---|
| GMM (EM) | Soft memberships, own covariance and weight | Σₖ = σ²I equal, πₖ = 1/K, σ² → 0 (same hard labels at any σ² with these restrictions, for fixed centers) |
| Shared-covariance GMM | Mahalanobis geometry | After whitening with the shared covariance |
| Fuzzy C-means | Graded memberships | m → 1 |
| Ward | Greedy merges, same cost | Its K-cut equals the optimum when greedy merges happen to be optimal |
| PCA | Real-valued instead of one-hot memberships | Never equal; gives a lower bound (tight in easy cases) |
| K-medoids / K-medians | Center restricted / median with L1 | Never exactly; close for dense symmetric clusters |
| Kernel K-means | Distances in a feature space | Linear kernel |
| Spectral clustering | Representation from graph eigenvectors | K-means is its last step |
| Bregman clustering | Any Bregman divergence | Divergence = squared Euclidean |
| Spherical K-means | Cosine on unit vectors | Data already normalized (plus center renormalization) |
| Vector quantization | Goal: reconstruction | Always the same algorithm |

---

## 12. Self-check

1. Derive the GMM responsibility for equal round covariances and equal weights, and show what happens as σ² → 0. [2.2]
2. Centers at 0 and 6, point x = 2, equal weights. Compute γ for the first center when σ² = 4. [2.3]
3. Two round clusters at 0 and 8, σ² = 2, weights 0.9 and 0.1. Where is the GMM boundary? Where is K-means'? [2.4]
4. Why does the wide cluster win on both sides of the narrow one in Section 2.5? [2.5]
5. Give two reasons to prefer K-means over a full-covariance GMM. [2.7]
6. One Gaussian (σ = 1), K = 2. Where do K-means' centers converge, and why? [3.3]
7. Explain in one sentence why PCA is a relaxation of K-means, and state the lower bound. [4]
8. Points (0,0), (0,2), (6,0), (6,2), K = 2. Compute the PCA lower bound and the best K-means cost. [4.2]
9. Ward: clusters {1, 3} and {9} merge. What is ΔJ? [5.1]
10. Why does the mean stay optimal for every Bregman divergence? [8.3]
11. For unit vectors, express squared Euclidean distance in terms of cosine. [9]
12. d = 64 split into 4 sub-vectors with K = 256 each. How many bytes per vector? How many representable vectors? [10]

<details>
<summary>Answers to the numeric ones</summary>

- **Q2.** Squared distances 4 and 16, difference 12. γ = 1/(1 + exp(−12/8)) = 1/(1 + 0.223) ≈ **0.82**.
- **Q3.** Shift = 2 × ln(9) / 8 = 2 × 2.197 / 8 ≈ 0.55, so GMM boundary ≈ **4.55** (pushed toward the small cluster). K-means: **4**.
- **Q6.** At **±0.80** (√(2/π)), the means of the two half-Gaussians on either side of 0: forcing points into two groups splits the single bell at its middle.
- **Q8.** Scatter: along x, values 0, 0, 6, 6 around 3 → 4 × 9 = 36; along y, 0, 2, 0, 2 around 1 → 4 × 1 = 4. Eigenvalues 36 and 4, so the bound is J ≥ **4**. Best K-means: left pair and right pair, each point 1 from its center → J = 4 × 1 = **4**. Tight.
- **Q9.** n_a = 2 (mean 2), n_b = 1 (mean 9): (2 × 1 / 3) × 7² = (2/3) × 49 ≈ **32.7**.
- **Q11.** ‖a − b‖² = 2 − 2·cos(a, b).
- **Q12.** 4 codes of one byte = **4 bytes**; 256⁴ = 2³² ≈ **4.3 billion** representable vectors.

</details>

---

**This completes the K-means series.** Parts 1 to 6 cover fundamentals, assumptions and failure modes, initialization, choosing K, scale and production, and relatives. A natural next topic is the Gaussian Mixture Model itself (EM in depth, covariance types, degeneracy, BIC), which builds directly on Section 2 here, or DBSCAN/HDBSCAN, the density-based alternatives that Part 2 recommended for non-convex shapes and noise.