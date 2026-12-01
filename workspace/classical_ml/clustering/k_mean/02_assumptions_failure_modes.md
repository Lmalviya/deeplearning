# K-Means, Part 2: Assumptions and Failure Modes

> **How to read this.** Part 1 ended with one sentence: *K-means describes each cluster by a single center and judges a point only by its squared distance to that center.* This whole part is that sentence followed to its consequences. We first derive the assumptions from how the algorithm is built, then take each failure one at a time: what breaks, why (with a picture and numbers), how to detect it, what to use instead, and how to say it in an interview.
>
> **Part 2 covers:** where the assumptions come from, unequal spread, unequal sizes, stretched clusters, curved shapes, outliers, feature scaling, categorical features, high dimensions, and the "it always finds clusters" trap.
>
> **Prerequisite from Part 1:** the cost J (sum of squared distances to centers), the "pair view" of J (Section 2.3), why the center is the mean, and the midpoint boundary (Section 4.3).

---

## 1. Where the assumptions come from

### 1.1 "But K-means has no probability model. How can it assume anything?"

This confuses many people, so let us be precise about what "assumption" means here.

An **assumption** of a method is a condition on the data under which the method's answer matches the real groups. When the condition is false, the method still runs and still returns an answer; the answer is just wrong. Linear regression "assumes" linearity in this sense: it runs fine on curved data, it just fits a bad line.

K-means does not write its assumptions down as a probability model. They are hidden inside three design choices. Find the design choices, and the assumptions fall out.

### 1.2 Design choice 1: one point per cluster

A cluster is stored as **one point** (its center). Nothing else. No width, no direction, no count.

So K-means **cannot know** that one cluster is wide and another tight, that one is stretched in some direction, or that one has 10 times more points. Any information about a cluster other than "where is its middle" is thrown away.

### 1.3 Design choice 2: the nearest center wins

A point goes to the closest center. Ask: where is the boundary between two clusters? It is the set of points **equally far from both centers**. In 2D that is a straight line through the midpoint of the two centers, at a right angle to the line joining them (the perpendicular bisector). In higher dimensions it is a flat plane (hyperplane).

![Figure 1](assets/02_assumptions_failure_modes/figure_1.png)

*The boundary is fully determined by the two center positions. Move the centers and the boundary moves; change anything else about the clusters and the boundary does not move at all.*

Two consequences:

- **The boundary ignores spread and size.** It sits exactly halfway, whether one cluster is wide and the other tight, or one has 1,000 points and the other 30.
- **Every cluster is a convex region.** Each cluster's region is the intersection of "closer to me than to center j" half-planes, one for every other center j. Intersections of half-planes are always convex (Section 5 explains why this matters).

### 1.4 Design choice 3: squared Euclidean distance

Distance is the square root of the sum over features of squared differences, and K-means uses its square:

- **Every feature counts equally, in its own units.** A feature measured in rupees and one measured in years are added together as if their numbers were comparable (Section 7).
- **Squaring punishes far points heavily.** A point 10 units away costs 100, one 100 units away costs 10,000. So extreme points have outsized influence (Section 6).
- **All directions are treated the same.** A step of 1 unit north costs the same as a step of 1 unit east. That is what "spherical" means: the method has no notion of a cluster being naturally longer in one direction (Section 4).

### 1.5 Design choice 4 (a quiet one): K is fixed and every point must belong

You choose K. The method always returns exactly K groups and forces every point, including obvious noise, into one of them. There is no "none of the above" (Sections 6 and 10).

### 1.6 Putting it together: the data K-means is built for

Read the design choices backwards and you get the picture of data on which K-means works perfectly:

![Figure 2](assets/02_assumptions_failure_modes/figure_2.png)

**K round blobs, each with roughly the same spread, roughly the same number of points, reasonably far apart, no extreme outliers, on features measured on comparable scales.**

### 1.7 The probabilistic view, in one paragraph

You can make the same statement with probability. Suppose the data were generated like this: pick one of K groups with **equal probability**, then draw the point from a **round bell curve (Gaussian) around that group's center, with the same width for every group**. If you fit that model and force each point to pick its single most likely group, you get exactly K-means. So K-means is the right tool when the data came from "K equal, round, equally likely Gaussian blobs". The general version of this model, where each blob may have its own width, direction and probability, is the Gaussian Mixture Model (GMM). Part 6 shows the exact derivation; for now, keep the picture.

> **Interview question: "K-means has no explicit probabilistic model. So what are its assumptions?"**
>
> **Model answer:** "Its assumptions are implied by how it works, so I would derive them from three design choices.
>
> First, each cluster is summarized by a single center, and nothing else, so K-means cannot represent clusters that differ in spread, shape or size.
>
> Second, each point goes to the nearest center, so the boundary between two clusters is the perpendicular bisector of their centers. That boundary ignores how wide or how big each cluster is, and every cluster region is convex.
>
> Third, the cost is squared Euclidean distance, so all features count equally in their raw units, all directions count equally, and far points have quadratic influence.
>
> So K-means works well when clusters are roughly round, of similar spread and similar size, convex, separated, without heavy outliers, and the features are on comparable scales. Also, K is given and every point must be assigned, so it assumes there is no noise class.
>
> Probabilistically, this is exactly a Gaussian mixture where all components are round, share the same variance and have equal weights, with hard assignments. Each assumption is one of those restrictions, and GMM is what you get when you relax them."

---

## 2. Failure 1: clusters with different spreads

### 2.1 Intuition

Picture a wide cloud of points next to a tight little knot. The truth: one wide group, one tight group. K-means puts the boundary **halfway between the two centers**. But the wide group's points reach much further out than the tight group's. So the wide group's outer edge, the side facing the tight group, lies past the halfway line and gets handed to the tight group.

![Figure 3](assets/02_assumptions_failure_modes/figure_3.png)

*Left: truth. Right: K-means. The background color shows the K-means regions. Every blue point on the orange side was taken from the wide group, 31 of 300.*

### 2.2 Why, exactly

A point belongs to the wide group in reality, but K-means only asks: "which center is closer?" Being closer to the tight group's center does **not** mean the point is likely to belong to the tight group. A point 2.5 units from the tight center (spread 0.35) is 7 standard deviations out: almost impossible for the tight group. The same point 3 units from the wide center (spread 2) is only 1.5 standard deviations out: completely normal for the wide group.

A method that measures distance **in units of each cluster's own spread** gets this right. GMM does exactly that (here it scores ARI 0.99 vs K-means 0.80; ARI = 1 means perfect agreement with the truth).

### 2.3 How to detect it, and what to do

- **Detect:** compare per-cluster spreads (e.g., average distance to center per cluster). Very different spreads, plus a boundary cutting through a dense region, is the signature.
- **Fix:** GMM (each component learns its own width), or density-based clustering.

> **Interview question: "What happens when clusters have very different variances?"**
>
> **Model answer:** "K-means draws the boundary at the midpoint between the two centers, because it only compares distances to centers. It has no idea one cluster is wider. So the wide cluster's edge that faces the tight cluster crosses the midpoint and gets assigned to the tight cluster, even though those points are typical for the wide cluster and very unlikely for the tight one. The correct comparison is distance measured relative to each cluster's spread, which is what a Gaussian mixture model does, so I would use GMM there."

---

## 3. Failure 2: clusters with different sizes (even when well separated)

This is the deepest failure in this part and the one interviewers like to push on. The surprising part: **K-means is not stuck. It finds the lowest cost. The lowest-cost answer is simply the wrong answer.**

### 3.1 The setup

One big cluster: 1,000 points, spread 1.5. One small, tight cluster: 30 points, 7 units to the right. Visibly separated. Ask for K = 2.

![Figure 4](assets/02_assumptions_failure_modes/figure_4.png)

*Left: the true grouping, J = 4,418. Right: what K-means returns: it cuts the big cluster in half and lumps the small cluster in with the right half. J = 3,905. The wrong answer has a lower cost.*

### 3.2 Intuition: K-means spends its centers where they save the most cost

K-means has a fixed budget of K centers. It places them to make J as small as possible. So each center goes wherever it **removes the most cost**. Two options for the second center:

- **Option A: put it on the small cluster.** That removes the cost of 30 points being far from the big cluster's center. Thirty points, even far ones, is not much cost.
- **Option B: put it inside the big cluster, splitting it in half.** Every one of the 1,000 points gets a center a bit closer. A small saving per point, but multiplied by 1,000.

J pays **per point**. So big populations "buy" centers. That is the core intuition: **K-means spends centers on mass, not on separation.**

### 3.4 Unequal size vs unequal spread: don't mix them up

| | Unequal spread (Section 2) | Unequal size (this section) |
|---|---|---|
| What goes wrong | A few edge points are assigned to the wrong side | A whole cluster is absorbed, another is split |
| Is K-means at its best cost? | Yes, but the boundary is in the wrong place | Yes, and the wrong answer has **lower** J |
| Root cause | Boundary ignores spread | Cost is summed per point, so mass attracts centers |

### 3.5 What to do

- **GMM:** each component has a weight (its share of points) and its own spread, so a small tight cluster is a perfectly good component.
- **DBSCAN / HDBSCAN:** clusters by density, so size does not matter.
- **If you must use K-means:** increase K (the small cluster may get its own center) and merge afterwards; check cluster sizes and look for one "cluster" that contains a visibly distinct sub-group.
- **Practical warning:** this is why K-means is a poor tool for finding a **rare segment** (fraud rings, a small premium segment). It will happily merge it into a neighbor.

> **Interview question: "Why does K-means fail on unequal cluster sizes, even when the clusters are well separated?"**
>
> **Model answer:** "Because the objective is a sum over points, so K-means places centers where they remove the most total cost, which is wherever there is the most mass. With one big cluster of N points and a small one of m points, K-means compares two options for a center: isolate the small cluster, which removes cost proportional to m times the squared distance, or split the big cluster, which removes cost proportional to N times its variance. Splitting a Gaussian through its middle removes about 64% of its variance along that direction, so when m·D² is smaller than about 0.64·N·σ², splitting wins.
>
> The important point is that this is not an optimization failure. The wrong answer genuinely has a lower within-cluster sum of squares; the objective itself is wrong for this data. More restarts will not help. I would use a GMM, which models cluster weights and spreads, or a density method. And I would be careful using K-means to find small segments like fraud rings."

---

## 4. Failure 3: stretched (elongated) clusters

### 4.1 A well-formed version of the question

*"Your data has clusters that are long and thin, stretched along one direction. This is common when features are correlated, such as height and weight, or spend and visits. What will K-means do, why, and how would you fix it?"*

### 4.2 What happens

![Figure 5](assets/02_assumptions_failure_modes/figure_5.png)

*Left: three long parallel groups. Middle: K-means cuts across them, producing three chunks that each contain pieces of all three groups (ARI ≈ 0, no better than chance). Right: GMM with full covariance recovers them (ARI 0.97).*

### 4.3 Why: use the pair view from Part 1

Part 1, Section 2.3 showed that J equals the sum of squared distances between **all pairs of points in the same cluster** (divided by cluster size). A long group contains pairs at opposite ends that are very far apart, and squaring makes them very expensive. K-means hates long groups.

Make it concrete. Take two groups, each a thin strip 12 units long and 1 unit wide, lying side by side 2 units apart.

- **True split (one strip per cluster).** Each cluster still has its full length. Variance along the length of a 12-unit strip is 12²/12 = **12 per point**. Separating the strips removes only the side-to-side spread: each point's center moves by 1 unit, saving about **1 per point**.
- **K-means split (cut both strips across the middle).** Each cluster is now 6 units long. Variance along the length drops to 6²/12 = 3, saving **9 per point**.

Saving 9 per point beats saving 1 per point. Cutting across the stretch is simply cheaper. Again, K-means is not confused; its objective prefers the wrong answer.

The underlying reason is design choice 3: squared Euclidean distance treats every direction the same, so a cluster that is naturally long in one direction looks like it "should" be cut.

### 4.4 Fixes, and their conditions

1. **GMM with full covariance.** Each component learns its own ellipse (its length and direction). This is the general fix.
   *A subtle trap seen in the figure's experiment:* GMM is usually started from a K-means solution. Here, K-means' answer was wrong, and GMM started from it stayed wrong (ARI ≈ 0). With random starts and several restarts it reached 0.97. So if K-means fails, initialize GMM some other way.
2. **Transform the data so the clusters become round, then use K-means.** This works when **all clusters are stretched the same way** (same shape, same direction). Divide out that common stretch (this is called whitening with the within-cluster covariance) and the clusters become round, so K-means works again.
   *Caveat:* do **not** whiten with the covariance of the whole dataset. That covariance includes the separation **between** clusters, so whitening with it shrinks the very direction that separates them.
3. **Remove the correlation at the source:** pick less redundant features, or use PCA and then decide how to weight components.

> **Interview question: "What does K-means do with long, thin (elongated) clusters, and why?"**
>
> **Model answer:** "It cuts them across their long side. The within-cluster sum of squares equals the sum of squared distances between all pairs of points in a cluster, scaled by size, so a long cluster is expensive because its two ends are far apart. Cutting across the long direction reduces that cost much more than separating the clusters correctly. For example, with two parallel strips 12 units long and 2 apart, cutting both in half saves about 9 per point, while the correct split saves about 1 per point. Squared Euclidean distance treats all directions equally, so K-means cannot represent a cluster that is naturally long.
>
> If every cluster has the same stretch, I can whiten using the within-cluster covariance and K-means works again; whitening with the global covariance is wrong because it includes the between-cluster spread. In general I would use a GMM with full covariance, initialized with random restarts rather than from the K-means answer, since starting from K-means can inherit the wrong solution."

---

## 5. Failure 4: curved, non-convex shapes

### 5.1 What "convex" means

A shape is **convex** if, for any two points inside it, the straight line between them stays inside. A circle, a square, an egg: convex. A crescent moon, a ring, a banana: not convex.

![Figure 6](assets/02_assumptions_failure_modes/figure_6.png)

*Left: a moon shape. The straight line between its two tips passes through empty space outside the moon. Right: a K-means region. Any straight line between two of its points stays inside.*

From Section 1.3: every K-means region is an intersection of half-planes, which is always convex. **So no single K-means cluster can be a moon or a ring.** No amount of tuning, restarts or data changes this.

### 5.2 What happens

![Figure 7](assets/02_assumptions_failure_modes/figure_7.png)

*Left: two moons cut by a straight line. Middle: two rings split into left and right halves instead of inner and outer. Right: DBSCAN, which follows dense regions, gets the moons exactly right (ARI 1.00).*

Notice the rings: K-means' answer puts points from the inner and outer ring together. The inner ring's center would be the middle of the picture, the same as the outer ring's center. Two clusters with **the same center** are impossible to separate with nearest-center rules.

### 5.3 What to use instead

- **DBSCAN / HDBSCAN:** a cluster is any region you can walk through without crossing empty space. Handles any shape, and labels isolated points as noise.
- **Spectral clustering:** builds a graph connecting nearby points, then clusters the graph. It turns curved, connected shapes into groups K-means can split. (Its last step is actually K-means on a transformed representation; Part 6.)
- **Feature engineering:** for rings specifically, distance from the middle (radius) is a feature on which K-means works.

> **Interview question: "Can K-means find a ring-shaped or moon-shaped cluster? Why not?"**
>
> **Model answer:** "No. Each point goes to its nearest center, so each cluster region is the set of points closer to its center than to every other center. That is an intersection of half-spaces, which is always convex. A ring or a crescent is not convex, so no K-means cluster can have that shape. For two concentric rings it is even worse: both rings have the same center, so nearest-center assignment cannot tell them apart at all. I would use DBSCAN or HDBSCAN, which follow density, or spectral clustering, or engineer a feature like the radius that makes the groups separable."

---

## 6. Failure 5: outliers

### 6.1 Two different kinds of damage

**Damage 1: dragging a center.** Part 1, Section 3 showed that with squared distance, each point pulls the center with a force proportional to its distance. One point far away pulls very hard. For 1, 2, 3, 4, 20, the mean is 6, while four of the five points are between 1 and 4. The center no longer describes the cluster.

**Damage 2: stealing a whole center.** This one is less obvious and more harmful.

![Figure 8](assets/02_assumptions_failure_modes/figure_8.png)

*Left: three clean groups, three centers. Right: add 4 extreme points (out of 304). K-means gives one entire center to those 4 points and merges two real groups under one center.*

Why would it spend a center on 4 points? Because they are about 25 units away, and squared distance makes each one cost about 625 if left with a real cluster's center: about 2,500 in total. Merging two genuine groups costs much less than that. So, exactly as in Section 3, **K-means spends centers where they remove the most cost, and outliers are very expensive.**

### 6.2 Measuring robustness: the breakdown point

The **breakdown point** of an estimate is the fraction of points you must corrupt to move it arbitrarily far. The mean's breakdown point is **0**: one single point, moved far enough, moves the mean anywhere. The median's breakdown point is **50%**. This is the formal reason for the fixes below.

### 6.3 What to do

- **Clean first:** detect and remove or cap extreme values (domain limits, percentiles, Isolation Forest), then cluster.
- **K-medoids or K-medians:** centers that are not dragged by single far points (the medoid must be a real data point; the median ignores how far the extremes are).
- **Trimmed K-means:** at each step, ignore the α fraction of points farthest from their centers when computing means.
- **DBSCAN:** marks isolated points as noise instead of forcing them into a cluster.
- **Transform heavy-tailed features** (log) so "outliers" are pulled in (Section 7).

> **Interview question: "Why is K-means sensitive to outliers?"**
>
> **Model answer:** "Two reasons, both from squared distance. First, the center is the mean, and with squared distance each point pulls the center proportionally to its distance, so one far point drags the center away from where most points are. The mean has a breakdown point of zero: one point can move it anywhere. Second, and worse, an outlier's cost grows with the square of its distance, so K-means may dedicate an entire center to a handful of outliers, because that removes more cost than covering a real cluster properly. Then two real clusters get merged. Fixes: remove or cap outliers first, use K-medoids or K-medians, trimmed K-means, or DBSCAN, which labels noise explicitly."

---

## 7. Data preparation A: feature scaling

### 7.1 Why scale at all

Squared distance adds up one squared difference per feature:

$$\lVert a-b\rVert^2 = (\text{income}_a - \text{income}_b)^2 + (\text{age}_a - \text{age}_b)^2$$

Suppose income is in ₹ hundreds (values like 500 to 4,000) and age in years (20 to 65). A typical income difference of 500 contributes 500² = 2,50,000. A typical age difference of 30 years contributes 30² = 900. **Income is about 280 times more influential**, only because of the units chosen.

![Figure 9](assets/02_assumptions_failure_modes/figure_9.png)

*The data contains two real groups by age (young and old). Left: in raw units K-means ignores age entirely and splits by income (ARI ≈ 0). Right: after standard scaling (each feature rescaled to mean 0, standard deviation 1), K-means finds the age groups perfectly (ARI 1.00).*

A useful way to say it: **the units you choose are a weighting you did not mean to choose.** Multiplying a feature by w multiplies its contribution to squared distance by w², so its influence by w².

### 7.2 Is standard scaling always correct? No.

Standard scaling gives every feature the **same variance**, which means the same vote. That is a choice, and it can be a bad one.

**Problem 1: noise gets promoted.** Suppose one feature carries the real groups, and many others are near-constant measurement noise. In raw units the noise features have tiny variance, so they barely affect distances. Standard scaling stretches each one up to variance 1, giving pure noise the same vote as the real signal.

Experiment: one informative feature (two groups at −5 and +5, spread 1) plus some noise features with spread 0.05.

| Noise features added | ARI, raw units | ARI, after standard scaling |
|---|---|---|
| 5 | 1.00 | 1.00 |
| 20 | 1.00 | 0.35 |
| 50 | 1.00 | 0.02 |
| 100 | 1.00 | 0.00 |

Raw units were perfect. Scaling destroyed the clustering. With many noise features at full weight, the random spread across them looks as big as the real separation, and K-means splits along noise instead.

**Problem 2: the signal gets shrunk.** A feature that separates two groups has a large standard deviation **because of** that separation (here, √(5² + 1²) ≈ 5.1). Dividing by it shrinks the separation to about 2 units, the same scale as a featureless variable. Scaling penalizes exactly the features that carry cluster structure.

**Problem 3: outliers and skew distort the scale.** Income is heavily skewed: a few very high earners inflate the standard deviation, so after scaling, most customers are squeezed into a narrow band.

### 7.3 What to do instead (a checklist)

1. **Transform skewed features first.** Money, counts and durations usually need a log (or log1p) before anything else.
2. **Use robust scaling when outliers exist:** subtract the median and divide by the interquartile range, which extreme values do not inflate.
3. **Decide feature weights deliberately.** If the business cares about spending behavior more than demographics, give those features more weight. Domain knowledge belongs here.
4. **Drop irrelevant features rather than scaling them up.** Every feature you include gets a vote.
5. **Check sensitivity:** if different reasonable scalings produce very different clusters, the structure is weak or depends on your choices; report that.

> **Interview question: "Why must you scale features for K-means? Is standard scaling always correct?"**
>
> **Model answer:** "K-means uses squared Euclidean distance, which adds up squared differences across features, so a feature measured in large units dominates. For example, income in rupees differs by thousands while age differs by tens, so income can be hundreds of times more influential just because of units, and K-means effectively ignores age. Scaling puts features on a comparable footing.
>
> But standard scaling is itself a weighting choice, giving every feature equal variance. That fails in three ways. It promotes noise: a near-constant noise feature gets the same vote as the real signal, and with many of them the clustering can collapse; in a simulation, one real feature plus 20 noise features dropped from perfect recovery to ARI 0.35 after scaling. It shrinks the signal: a feature that separates clusters has a large variance because of that separation, so dividing by it reduces the separation. And skewed or outlier-heavy features get a distorted scale.
>
> So I would log-transform skewed features, use robust scaling if there are outliers, drop irrelevant features rather than letting them vote, weight features by business importance, and check whether the clusters are stable under reasonable alternative scalings. For categorical features, scaling does not solve the problem at all; you need a different distance or encoding."

---

## 8. Data preparation B: categorical features

### 8.1 Why the mean breaks

The center is the mean. What is the mean of "Delhi, Mumbai, Mumbai"? It does not exist. K-means needs numbers, so people encode categories as numbers. Each common encoding brings its own problem.

### 8.2 Label encoding (Delhi = 1, Mumbai = 2, Pune = 3): never

This invents an order and distances that are not real. It says Delhi is closer to Mumbai (distance 1) than to Pune (distance 2), and that the "average" of Delhi and Pune is Mumbai. The cities' numbering is arbitrary; renumber them and the clusters change.

### 8.3 One-hot encoding: runs, but with hidden weightings

Delhi = (1, 0, 0), Mumbai = (0, 1, 0), Pune = (0, 0, 1). Now every pair of cities is the same distance apart: squared distance 1 + 1 = **2**. Fair. But consider combining it with a standardized numeric feature:

| Customer | City | Income (standardized) | Squared distance to A |
|---|---|---|---|
| A | Delhi | 0.0 | — |
| B | Mumbai | 0.0 | 2.00 (city differs) |
| C | Delhi | 1.4 | 1.96 (income differs by 1.4 std) |

So "a different city" is treated as equal to "income 1.4 standard deviations apart". Nobody decided that; it is an accident of the encoding. Change to a different scaling and the trade-off changes.

**What the center means.** A cluster of 6 Delhi and 4 Mumbai customers has center (0.6, 0.4, 0). That is not a city; it is the share of each city. A neat fact worth knowing: for one-hot features, a cluster's cost from that feature is n·(1 − Σ p²), where p are the category shares. That is n times the **Gini impurity** (the same measure decision trees use). So K-means on one-hot data pushes clusters toward having a single dominant category. Not meaningless, but you still do not control how it trades off against numeric features.

**More problems:**

- **Binary 0/1 values make the space lumpy.** Many points share exact distances, creating ties and unstable assignments.
- **Rare categories barely count.** A category held by 1% of a cluster changes its impurity very little, so rare but important categories (for example "enterprise customer") get ignored.
- **Many one-hot columns can swamp a few numeric ones** if you scale each column individually.

### 8.4 What to use instead

| Method | How it handles categories | When |
|---|---|---|
| **K-modes** | Distance = number of mismatched categories; center = most common category per feature | All features categorical |
| **K-prototypes** | Numeric part with squared distance + categorical part with mismatches, and an explicit weight γ between them | Mixed data; γ makes the trade-off a decision instead of an accident |
| **K-medoids with Gower distance** | Gower averages a per-feature similarity suited to each type (range-scaled numeric, match/mismatch categorical) | Mixed data, any distance needed |
| **Embeddings** | Learn numeric vectors for categories (or for whole customers), then K-means | Many categories, rich behavior data |
| **Cluster numerics, then profile** | Cluster on numeric behavior only, then describe each cluster's category mix | When categories are descriptive rather than defining |

> **Interview question: "How do you handle categorical features in K-means?"**
>
> **Model answer:** "The centroid is a mean, and categories have no mean, so plain K-means does not apply directly. Label encoding is wrong because it invents an order and distances between categories. One-hot encoding runs, and every category pair becomes equally distant, but it introduces an arbitrary trade-off with numeric features: with one-hot plus standardized income, a different city costs about the same as a 1.4 standard deviation income difference, which nobody chose. The centroid becomes a vector of category shares, and the cost for that feature becomes the Gini impurity of the cluster. Rare categories barely matter and binary features create ties.
>
> Better options are K-modes for purely categorical data, K-prototypes for mixed data, where the weight between numeric and categorical parts is an explicit parameter, or K-medoids with Gower distance. With many categories I would learn embeddings first. Sometimes the cleanest approach is to cluster on numeric behavior and then profile clusters by category."

---

## 9. Failure 6: many features (high dimensions)

### 9.1 Distance concentration

Squared distance is a sum over d features. When features are roughly independent, that sum grows in proportion to d, but its random fluctuation grows only like √d. So relative to its size, the fluctuation shrinks: **all distances start to look the same.**

![Figure 10](assets/02_assumptions_failure_modes/figure_10.png)

*Left: for random points, the gap between the nearest and the farthest point, relative to the nearest, collapses as d grows: 48 at d = 2, about 1.3 at d = 20, about 0.1 at d = 1,000. Right: three real groups live in 2 features; adding pure-noise features destroys K-means' ability to find them (ARI 0.80 → 0.31 with 20 noise features → 0.01 with 200).*

If every point is nearly equally far from every center, "nearest center" is decided by noise.

### 9.2 Why noise features drown real structure

Each noise feature adds, on average, the same amount to every distance. That alone would not change which center is nearest. The problem is the **random part**: each noise feature also adds a random fluctuation, and those fluctuations add up across features while the real difference between groups stays the same size. Past some point, the fluctuations are larger than the real separation. Fewer points per cluster make it worse, because the centers themselves are also estimated noisily in every one of those dimensions.

### 9.3 What to do

- **Select features with a reason** to believe they relate to the groups you care about. More is not better.
- **Reduce dimensions first:** PCA keeps the directions with the most variance, which often (not always) carry the cluster structure. PCA and K-means fit together very naturally (Part 6 explains the exact connection).
- **For text and embeddings:** normalize vectors to length 1 and use cosine similarity (spherical K-means), which focuses on direction instead of magnitude.
- **Use learned representations** (embeddings from a model trained on the task) rather than hundreds of raw columns.

> **Interview question: "What happens to K-means in high dimensions?"**
>
> **Model answer:** "Two things. First, distance concentration: squared distance is a sum over features, which grows like d while its fluctuation grows like √d, so in high dimensions all points look roughly equally far apart, and 'nearest center' becomes unreliable. Second, irrelevant features: each noise feature adds random fluctuation to every distance, and those fluctuations accumulate across features while the real separation between clusters stays fixed, so the real structure gets drowned out. In a simulation with 3 real groups in 2 features, adding 20 noise features cut agreement with the truth from 0.8 to about 0.3. The fixes are feature selection, PCA before clustering, cosine-based spherical K-means for embeddings, and using learned representations."

---

## 10. The trap: K-means always finds clusters

Give K-means pure random noise and ask for 4 clusters. You get 4 clusters.

![Figure 11](assets/02_assumptions_failure_modes/figure_11.png)

*Uniform random points with no structure at all. K-means returns four tidy, well-defined regions and centers, and nothing in the output warns you.*

This follows from design choice 4: K is fixed and every point must belong. The algorithm answers "how do I best cut this data into K pieces?", not "are there K groups here?". Both the elbow plot and the silhouette score will produce some number. You must test against the possibility of **no structure**: for example the gap statistic (compares against random reference data), stability across resamples (real clusters reappear, artificial cuts move around), and whether the clusters differ on something they were not built from. These are covered in Part 4 (choosing K and validation).

> **Interview question: "How do you know the clusters K-means found are real?"**
>
> **Model answer:** "K-means always returns K clusters, even on uniform noise, because it only answers how best to cut the data into K pieces. So I check three things. Statistically, compare against a no-structure baseline, for example with the gap statistic, which compares the within-cluster cost to that on random reference data. Stability: re-run on bootstrap samples and different seeds; real clusters reappear, arbitrary cuts move. And external validity: the clusters should differ on outcomes they were not built from, such as future spend, or lead to different results when acted on."

---

## 11. Summary: every failure from three design choices

| Failure | Which design choice causes it | Signature | Fix |
|---|---|---|---|
| Different spreads | One point per cluster + midpoint boundary | Edge of the wide cluster assigned to the tight one | GMM |
| Different sizes | Cost summed per point (mass attracts centers) | Big cluster split, small one absorbed; lower J than truth | GMM, HDBSCAN, larger K then merge |
| Stretched clusters | Squared Euclidean treats all directions equally | Clusters cut across their long side | GMM (full covariance), whitening with within-cluster covariance |
| Curved shapes | Nearest-center gives convex regions | Straight cuts through moons; rings split in halves | DBSCAN, spectral, feature engineering |
| Outliers | Squared distance + mean (breakdown point 0) | Dragged centers; a center spent on a few points | Clean, K-medoids/medians, trimmed K-means, DBSCAN |
| Unscaled features | Raw units added together | Clusters follow the largest-unit feature | Log, robust scaling, deliberate weights |
| Categorical features | Center is a mean | Fake orders (label encoding), arbitrary trade-offs (one-hot) | K-modes, K-prototypes, Gower + K-medoids |
| High dimensions | Squared distance summed over many features | Unstable, noise-driven clusters | Feature selection, PCA, cosine, embeddings |
| Clusters on noise | K fixed, every point assigned | Neat clusters on structureless data | Gap statistic, stability, external validation |

---

## 12. Self-check before Part 3

Answer without looking back. Brackets point to the section.

1. Without using the word "Gaussian", list the assumptions of K-means and derive each from a design choice. [1]
2. Why is the boundary between two clusters a straight line, and what two things does it ignore? [1.3]
3. A point is 2 units from a tight cluster's center (spread 0.3) and 3 units from a wide cluster's center (spread 2). Where does K-means put it, and where does it really belong? [2]
4. Big cluster: N = 2,000, σ = 1. Small cluster: m = 20, at distance D = 6 from the nearer half's center. Will K-means isolate the small cluster? [3.3]
5. Explain, using the pair view of J, why K-means cuts long clusters across. [4.3]
6. Why can two concentric rings never be separated by K-means? [5.2]
7. Why might K-means spend a whole center on 3 outliers? [6.1]
8. Give one case where standard scaling makes K-means worse. Explain why. [7.2]
9. One-hot plus standardized numeric: a different category equals how many standard deviations of a numeric feature? [8.3]
10. Why does adding noise features hurt even though each adds the same amount to every distance on average? [9.2]
11. Name two ways to check that clusters are not artifacts. [10]

<details>
<summary>Answers to the numeric ones</summary>

- **Q3.** K-means: the tight cluster, because 2 < 3. Really: the wide cluster. Measured in each cluster's own spread, the point is 2 / 0.3 ≈ 6.7 standard deviations from the tight center (essentially impossible) but only 3 / 2 = 1.5 from the wide one (normal).
- **Q4.** Saving from splitting ≈ 0.64 × 2,000 × 1² = 1,280. Cost of merging ≈ 20 × 6² = 720. Since 720 < 1,280, K-means splits the big cluster and absorbs the small one. It would need m·D² > 1,280, for example D > 8 with m = 20.
- **Q9.** Squared distance of a category mismatch is 2, so it equals a numeric difference of √2 ≈ 1.41 standard deviations.

</details>

---

**Next: Part 3, Initialization and local optima.** Part 1 showed that K-means can stop in a bad place. Part 3 explains how to start well: random initialization and why it fails, k-means++ step by step with its guarantee, why it samples by squared distance rather than taking the farthest point, k-means|| for distributed data, restarts (n_init), and empty clusters.