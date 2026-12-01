# K-Means, Part 1: Fundamentals

> **How to read this.** Each idea is built in the same order: the intuition first, then a picture, then the math, then how to say it in an interview. Interview questions sit **inside** the section that teaches them. Try to answer each one out loud before reading the model answer.
>
> **Part 1 covers:** what K-means is trying to do, the cost it minimizes, why the center is the mean, the algorithm, why it stops (and why it can stop in the wrong place), complexity, and the "is it supervised / deterministic" questions.
> **Not yet:** assumptions, failure modes, scaling, initialization tricks, choosing K. Those are Part 2 onward, and they build on everything here.

---

## 1. The problem K-means solves

### 1.1 Intuition

Imagine you run an online store. For each customer you know two numbers: how many times they visit per month, and how much they spend on average. You plot every customer as a dot.

Nobody tells you which customer belongs to which group. There is no "correct answer" column in your data. But when you look at the plot, your eye immediately sees groups.

![Figure 1](assets/01_fundamentals/figure_1.png)

*Left: what the algorithm receives. Right: what we hope it returns.*

Clustering is the job of turning the left picture into the right one automatically. K-means is the simplest way to do it, and it rests on one idea:

> **Each group is represented by one point, its center. A customer belongs to the group whose center is closest.**

If you understand this sentence, you understand 80% of K-means. Almost every interview question about it is a consequence of this sentence.

### 1.2 Notation used everywhere in these notes

| Symbol | Meaning | In the store example |
|---|---|---|
| **n** | number of data points | number of customers (say 1,00,000) |
| **d** | number of features (dimensions) of each point | 2 (visits, spend) |
| **K** | number of clusters, **chosen by you** before running | 3 |
| xᵢ | the i-th data point, a vector of d numbers | customer i = (visits, spend) |
| μₖ | the center (centroid) of cluster k, also d numbers | the "typical" customer of group k |
| Cₖ | the set of points assigned to cluster k | customers in group k |

---

## 2. How do we measure whether a clustering is good?

Before we can find the "best" groups, we need a number that says how good any grouping is. K-means is defined by this number. The algorithm comes later; it is just a way to make this number small.

### 2.1 Building the cost, one step at a time

**Step 1: How badly does one center represent one point?**
Draw a line from the point to its center. A short line means the center describes the point well. A long line means badly. So we use the distance.

**Step 2: Square it.** K-means uses the **squared** distance, ‖xᵢ − μₖ‖². Why squared, and not the plain distance? Three reasons, in order of importance:

1. **It makes the best center easy to find.** With squared distance, the best center for a group is simply the average of its points (Section 3). With plain distance, there is no formula; you need an iterative search.
2. **It punishes big errors heavily.** A point 2 units away costs 4; a point 10 units away costs 100. The algorithm works hard to avoid any point being very far from its center. (This is also why outliers hurt K-means so much; Part 2.)
3. **It connects to variance.** The sum of squared distances to the mean is exactly the variance multiplied by the count. So K-means is "make each group's variance small".

Squared Euclidean distance between two points a and b with d features:

$$\lVert a-b\rVert^2 = (a_1-b_1)^2 + (a_2-b_2)^2 + \dots + (a_d-b_d)^2$$

So computing it touches each of the d features once. Remember this; it matters for complexity in Section 6.

**Step 3: Add up over all points and all clusters.**

$$J = \sum_{k=1}^{K} \;\sum_{x_i \in C_k} \lVert x_i - \mu_k \rVert^2$$

Read it from the inside out: *for every cluster k, for every point in that cluster, take its squared distance to that cluster's center, and add everything up.*

J has several names you will hear in interviews. They all mean the same thing: **WCSS** (within-cluster sum of squares), **inertia** (scikit-learn's name), **distortion** (signal-processing name).

### 2.2 Seeing J

In the picture below, every point is joined to its center by a line. **J is the sum of the squared lengths of all those lines.** Good centers give short lines and small J. Bad centers give long lines and large J.

![Figure 2](assets/01_fundamentals/figure_2.png)

*Same data, two choices of centers. The good choice has J about 123; the bad one about 691.*

The goal of K-means, in one sentence: **choose the groups and the centers so that J is as small as possible.**

### 2.3 An equivalent view: "points in the same cluster should be close to each other"

You may read that K-means "minimizes pairwise squared distances". Here is what that means, with numbers.

Take one cluster with points {1, 2, 4}.

- **Center view.** The mean is 7/3 ≈ 2.33. Squared distances to it: (1 − 2.33)² + (2 − 2.33)² + (4 − 2.33)² = 1.78 + 0.11 + 2.78 = **4.67**.
- **Pair view.** Forget the center. Look at every pair of points in the cluster and take their squared distance: (1,2) → 1, (1,4) → 9, (2,4) → 4. Sum = 14. Divide by the number of points, 3: 14 / 3 = **4.67**.

Same number. This always holds:

$$\sum_{x_i \in C_k} \lVert x_i - \mu_k\rVert^2 \;=\; \frac{1}{|C_k|}\sum_{\text{pairs } i<j \text{ in } C_k} \lVert x_i - x_j\rVert^2$$

**Why it matters (intuition).** The center is just a bookkeeping device. What K-means really wants is that **every pair of points in the same group is close together**. The center is a shortcut: instead of comparing all pairs (expensive, about n² comparisons), you compare each point with one center (cheap, about n comparisons). This view also explains why K-means likes compact, round groups: a long, stretched group has some pairs that are very far apart, which costs a lot.

### 2.4 A second equivalent view: tight inside = far apart outside

Total spread of the data around its overall mean (the **total sum of squares, TSS**) splits into two parts:

$$\text{TSS} = \underbrace{\text{WCSS}}_{\text{spread inside groups}} + \underbrace{\text{BSS}}_{\text{spread between group centers}}$$

TSS is fixed by the data; it does not depend on how you group. So if you push WCSS down, BSS must go up by the same amount. **Making groups tight and making groups well separated are the same goal.** You do not need a separate term for "separation".

### 2.5 One warning about J

J always gets smaller when you add more clusters. With K = n (every point its own cluster), J = 0. So J can compare two clusterings **with the same K and the same features**, but you cannot use it alone to choose K. (Choosing K is Part 4.)

> **Interview question: "What does K-means optimize?"**
>
> **Model answer:** "K-means minimizes the within-cluster sum of squares: for every point, the squared Euclidean distance to the center of its assigned cluster, summed over all points. There are two equivalent ways to see this. First, it equals the sum of squared distances between all pairs of points in the same cluster, divided by the cluster size, so it really asks that points in the same cluster are close to each other. Second, total variance is fixed and splits into within-cluster plus between-cluster parts, so minimizing within-cluster spread automatically maximizes separation between clusters. One caveat: this cost always decreases as K increases, so it cannot choose K on its own."

---

## 3. Why the center must be the mean (and when it would be the median)

This is a favorite interview question because the answer reveals whether you understand the objective, or just memorized the algorithm.

### 3.1 The question, stated carefully

Suppose the groups are already decided. Look at one group. **Where should we put its center so that this group's cost is as small as possible?**

The answer depends entirely on **how we measure cost**.

### 3.2 Intuition: a tug of war

Think of each point as tied to the center with a rope. Each point pulls the center toward itself. The center settles where the pulls balance.

**With squared distance**, how hard does a point pull? The cost of a point is (x − c)². If you nudge the center slightly, the change in cost is proportional to (x − c), the distance itself. So **a point twice as far pulls twice as hard.**

**With absolute distance**, the cost is |x − c|. Nudge the center slightly and the cost changes by the same amount for every point, near or far. So **every point pulls with equal strength, only the direction matters.**

Now take five points: **1, 2, 3, 4, 20**. Put the center at 3 and look at the pulls.

![Figure 3](assets/01_fundamentals/figure_3.png)

- **Squared distance (top):** points on the left pull with strengths 2 and 1 (total 3). Points on the right pull with strengths 1 and 17 (total 18). The point at 20 pulls very hard because it is far. The pulls do not balance, so the center slides right. It stops only where left pulls equal right pulls: that point is the **mean, 6**.
- **Absolute distance (bottom):** two points pull left, two pull right, each with equal strength. Balanced already. The center stays at the middle point: the **median, 3**. Notice that the point at 20 could move to 2,000 and the median would not change at all.

### 3.3 Checking with numbers

| Center at | Squared cost Σ(x − c)² | Absolute cost Σ\|x − c\| |
|---|---|---|
| 3 (median) | 4 + 1 + 0 + 1 + 289 = **295** | 2 + 1 + 0 + 1 + 17 = **21** ✓ best |
| 6 (mean) | 25 + 16 + 9 + 4 + 196 = **250** ✓ best | 5 + 4 + 3 + 2 + 14 = **28** |

![Figure 4](assets/01_fundamentals/figure_4.png)

*Each curve is the total cost as you slide the center along the line. The squared cost is a smooth bowl with its bottom at the mean. The absolute cost is a V-shaped chain with its bottom at the median.*

### 3.4 The math (now that you know what to expect)

For one group with points x₁ … xₘ and center c, the squared cost is f(c) = Σ (xᵢ − c)².

This is a bowl-shaped (convex) function, so its lowest point is where the slope is zero:

$$f'(c) = -2\sum_{i=1}^{m}(x_i - c) = 0 \;\;\Rightarrow\;\; \sum x_i = m\,c \;\;\Rightarrow\;\; c = \frac{1}{m}\sum x_i = \text{mean}$$

Read the middle step as the tug of war: Σ(xᵢ − c) = 0 says "the pulls to the right exactly cancel the pulls to the left", with each pull equal to the distance.

With d features, the squared distance splits into one term per feature, so you can do this feature by feature: the best center is the mean in every coordinate, which is the mean vector.

For the absolute cost, the slope of |x − c| is just −1 or +1 (the sign). Setting the sum of signs to zero means "as many points on the left as on the right": that is the **median**.

### 3.5 Why this matters beyond the question

This creates a rule: **the distance and the center must match.**

| Cost per point | Best center | Algorithm name | Robust to outliers? |
|---|---|---|---|
| squared Euclidean | mean | K-means | No: one far point drags the mean |
| absolute (Manhattan, L1) | median (per coordinate) | K-medians | Yes |
| any distance, center must be a real data point | medoid | K-medoids | Yes |

If you change the distance but keep using the mean, the update step no longer lowers the cost, and the convergence guarantee (Section 5) is lost. That is why scikit-learn's KMeans does not let you pick another distance.

> **Interview question: "Why is the centroid the mean? Why not the median?"**
>
> **Model answer:** "Because of the objective. K-means minimizes squared Euclidean distance. If I fix which points are in a cluster and ask where the center should go to minimize the sum of squared distances, I take the derivative, set it to zero, and get that the center must satisfy: sum of (xᵢ − c) equals zero. That is exactly the mean. Intuitively, with squared distance each point pulls the center with a force proportional to its distance, and the mean is where those pulls balance.
>
> The median is the answer to a different objective: sum of absolute distances. There each point pulls with equal strength regardless of distance, so the balance point is where half the points are on each side, which is the median. That gives K-medians.
>
> The practical trade-off: the mean is sensitive to outliers, because a far point pulls hard. For example, for points 1, 2, 3, 4, 20 the mean is 6 but the median is 3. So if the data has outliers, K-medians or K-medoids is the better choice. And the distance and the center have to be chosen together; if you swap in Manhattan distance but keep the mean, the algorithm no longer optimizes anything consistent."

---

## 4. The algorithm: Lloyd's algorithm

### 4.1 The chicken-and-egg problem

We need to choose two things: **which group each point is in**, and **where each center is**.

- If we knew the **centers**, choosing the groups would be trivial: send each point to its nearest center.
- If we knew the **groups**, choosing the centers would be trivial: take the mean of each group (Section 3).

We know neither. The trick: **guess one, solve for the other, and alternate.** Each half-step is easy, and each one can only make J smaller.

(Finding the truly best answer directly is computationally very hard; it is NP-hard, meaning no known method does it efficiently for large data. So we settle for this alternating method, which is fast and usually good.)

### 4.2 The steps

1. **Initialize.** Pick K starting centers (for example, K random data points).
2. **Assignment step.** Keep centers fixed. Put each point in the group of its nearest center.
3. **Update step.** Keep groups fixed. Move each center to the mean of its group.
4. **Repeat** steps 2 and 3 until no point changes group (or the centers barely move).

### 4.3 Worked example by hand (1D)

Six points: **1, 2, 4, 7, 8, 10**. K = 2. We deliberately start badly: centers at **1 and 2**.

A useful fact for 1D: a point goes to whichever center is closer, so **the boundary between two clusters is the midpoint of their centers**.

![Figure 5](assets/01_fundamentals/figure_5.png)

*Triangles are the current centers; the dashed line is the boundary (midpoint). Each row is one iteration.*

**Iteration 1.** Centers 1 and 2. Boundary = (1 + 2)/2 = 1.5.
Group A = {1}, Group B = {2, 4, 7, 8, 10}.
New centers: A = 1, B = (2+4+7+8+10)/5 = **6.2**.
J = 0 + (2−6.2)² + (4−6.2)² + (7−6.2)² + (8−6.2)² + (10−6.2)² = 17.64 + 4.84 + 0.64 + 3.24 + 14.44 = **40.8**.

**Iteration 2.** Centers 1 and 6.2. Boundary = 3.6.
Now 2 is closer to 1 than to 6.2, so it moves to A. A = {1, 2}, B = {4, 7, 8, 10}.
New centers: A = **1.5**, B = 29/4 = **7.25**. J = **19.25**.

**Iteration 3.** Centers 1.5 and 7.25. Boundary = 4.375.
Now 4 is on A's side. A = {1, 2, 4}, B = {7, 8, 10}.
New centers: A = **2.33**, B = **8.33**. J = **9.33**.

**Iteration 4.** Centers 2.33 and 8.33. Boundary = 5.33. No point changes group. **Stop.**

What to notice:

- **J only went down:** 40.8 → 19.25 → 9.33. It never goes up (Section 5 explains why).
- **The centers "walked" toward the groups,** one point at a time switching sides.
- **The boundary only cares about where the centers are.** It does not care how many points each group has or how spread out they are. Keep this in mind: it is the root of several failure modes in Part 2.

### 4.4 The same thing in 2D

In 2D the boundary between two centers is a straight line cutting halfway between them at a right angle(triangle that has one interior angle measuring exactly 90°). With K centers these lines split the plane into K regions (shaded below), called **Voronoi cells**. Every point in a shaded region belongs to the center in it.

![Figure 6](assets/01_fundamentals/figure_6.png)

*Starting with three guesses bunched in the middle, the centers spread out to the three groups within two updates. J drops from about 1122 to 123.*

---

## 5. Why it always stops, and why it can stop in the wrong place

### 5.1 Why it always stops

Three simple facts:

1. **The assignment step never increases J.** Each point moves to a center at least as close as its old one, so its term in J can only shrink or stay the same.
2. **The update step never increases J.** For fixed groups, the mean is the best possible center (Section 3), so moving to it can only lower or keep J.
3. **There are only finitely many ways to split n points into K groups.** J strictly decreases every time the grouping actually changes, so no grouping can ever come back. You cannot keep going down forever through a finite list. So the algorithm must stop.

Think of it as walking downhill on a staircase with a finite number of steps: you can only go down, so you must reach a floor.

### 5.2 Why it can stop in the wrong place

"Stops" means: **no single assignment step or update step can improve J any more.** It does **not** mean J is the smallest possible. The landscape of J has many valleys, and the algorithm only walks downhill from wherever it started.

![Figure 7](assets/01_fundamentals/figure_7.png)

*Same data, two different starts. Run 2 started with two centers near the bottom-left group. They settled on one group and split it, while the third center sits between the other two groups. Every point is already nearest to its own center, and every center is already the mean of its points, so nothing moves. J is 691 instead of 123, more than 5 times worse, and the algorithm is stuck.*

Why can't a center "jump" to the empty group? Because a center only moves toward the points already assigned to it. A group that has no center nearby has no way to attract one.

**Hand example.** Four points at the corners of a wide rectangle: (0,0), (0,1), (10,0), (10,1). K = 2.

![Figure 8](assets/01_fundamentals/figure_8.png)

- Run A (left and right pairs): centers (0, 0.5) and (10, 0.5). Every point is 0.5 from its center. J = 4 × 0.25 = **1**.
- Run B (bottom and top pairs): centers (5, 0) and (5, 1). Every point is 5 from its center. J = 4 × 25 = **100**. Check: is (0,0) closer to (5,0) or (5,1)? To (5,0). So no point wants to move, and each center is already the mean of its pair. Stuck, 100 times worse.

**This is why K-means is run several times from different starts, and why starting smartly (k-means++) matters. Both are covered in Part 3.**

> **Interview question: "Does K-means always converge? To what?"**
>
> **Model answer:** "Yes, it always converges in a finite number of steps. The assignment step can only lower the cost, because each point moves to a center at least as close. The update step can only lower the cost, because the mean is the best center for a fixed group. And there are finitely many possible groupings, while the cost strictly drops whenever the grouping changes, so no grouping repeats and it must stop.
>
> But it converges to a local optimum, not the global one. It only walks downhill from its starting centers. A classic case: two starting centers fall into the same true group; they split that group, and another true group never gets a center, because a center only moves toward points already assigned to it. That is why we use k-means++ initialization and several restarts, and keep the run with the lowest cost."

---

## 6. Time and space complexity

### 6.1 How to answer this in an interview (the framework)

Never just say "O(nKd)". Walk through the algorithm one step at a time and count the work of each step. That shows you understand where the cost comes from, which is what the follow-up questions test.

**Step 1: define the symbols out loud.**
"Let n be the number of points, d the number of features, K the number of clusters, and T the number of iterations."

**Step 2: cost of one distance.**
"To compare a point with a center, I compute the squared Euclidean distance. That is one subtraction, one square and one addition for each of the d features, so one distance costs **O(d)**."

**Step 3: cost of assigning one point.**
"To find a point's nearest center, I must compute its distance to every center, K of them, and keep the smallest. That is K distances at O(d) each: **O(K·d)** per point."

**Step 4: cost of the assignment step.**
"I do that for all n points: **O(n·K·d)**."

**Step 5: cost of the update step.**
"To recompute the centers, I go through the n points once and add each point's d values into the running sum of its own cluster, then divide each sum by the count. Each point is added once, so that is **O(n·d)**, plus O(K·d) for the division, which is smaller."

**Step 6: one iteration, then the whole run.**
"One iteration is O(n·K·d) + O(n·d) = **O(n·K·d)**, because the assignment step dominates. Over T iterations: **O(n·K·d·T)**."

**Step 7: space.**
"I store the data, n·d numbers; the centers, K·d numbers; and one label per point, n numbers. So space is **O(n·d + K·d)**, which is O(n·d) in practice because K is much smaller than n. I do not need to store the full n × K distance table if I process one point at a time and keep only its best distance."

**Step 8: what about T?** (shows depth)
"In practice T is small, often 10 to 100 iterations, and implementations cap it (scikit-learn uses max_iter = 300). In theory, there exist specially built datasets where Lloyd's algorithm needs an exponential number of iterations, but on real data with a little noise it converges quickly."

### 6.2 Worked example to make it concrete

n = 10,00,000 customers, d = 20 features, K = 10 clusters.
One assignment step = 10⁶ × 10 × 20 = **2 × 10⁸** basic operations. A modern CPU core does roughly 10⁹ simple operations per second, so one iteration is a fraction of a second, and 50 iterations take seconds. Now try K = 10,000 and d = 256: one iteration is 10⁶ × 10⁴ × 256 ≈ 2.6 × 10¹² operations. That is why large-scale K-means needs tricks (mini-batches, GPUs, approximate search). Part 5 covers them.

### 6.3 Predicting follow-ups

| Follow-up | Answer, with the reason |
|---|---|
| "Which term would you attack first to speed it up?" | The assignment step, O(n·K·d), because it dominates. Options: use a sample of n (mini-batch), reduce d (PCA), or avoid computing every one of the K distances (triangle-inequality tricks like Elkan's, or approximate nearest-center search). |
| "What happens if K doubles?" | Each iteration takes about twice as long, because every point compares against twice as many centers. |
| "What happens if n doubles?" | Each iteration takes about twice as long. The number of iterations usually does not change much. |
| "How is it to assign a new point after training?" | O(K·d): compare it with each of the K centers. No need to look at the training data. This cheap prediction is a practical advantage over, for example, KNN. |

> **Interview question: "What is the time and space complexity of K-means?"**
>
> **Model answer:** Use the 8-step framework above, out loud, in that order. A compact spoken version:
>
> "Let n be the number of points, d the number of features, K the number of clusters and T the iterations. One squared distance costs O(d), one per feature. Assigning one point means computing its distance to all K centers, so O(K·d), and for all n points O(n·K·d). The update step adds each point into its cluster's sum once, O(n·d). The assignment dominates, so one iteration is O(n·K·d) and the whole run O(n·K·d·T). Space is O(n·d) for the data plus O(K·d) for the centers. T is usually small in practice, though it can be exponential in contrived worst cases."

---

## 7. Is K-means supervised? Is it deterministic? Hard or soft?

### 7.1 Is it supervised?

First, what does "supervised" mean? In supervised learning, each training example comes with the correct answer (a label y), and the model learns to reproduce those answers. You can measure error against the truth.

Now look at what K-means receives and does:

- **Input:** only the points X. There is no y column. In the store example, nobody told us which customer is "premium" or "occasional".
- **Objective:** J uses only the points and the centers. No label appears anywhere in the formula. Compare with logistic regression, whose loss compares predictions with the true y.
- **Output:** cluster numbers 0, 1, 2 that **the algorithm invents**. They are not predictions of any existing truth. "Cluster 2" has no meaning until a human looks at it and names it.
- **Evaluation:** because there is no truth, you cannot compute accuracy. You check internal quality, stability, and whether the groups are useful.

So K-means is **unsupervised**. A common confusion: "but I choose K, isn't that supervision?" No. K is a hyperparameter, a setting of the method, like the depth of a tree. Supervision means labels on the examples.

> **Interview question: "Is K-means supervised?"**
>
> **Model answer:** "No, it is unsupervised. Supervised learning needs a label for every training example and learns to predict it. K-means only gets the feature vectors; its objective, the within-cluster sum of squares, contains no labels at all. The cluster numbers it outputs are invented by the algorithm, so they only get meaning when we interpret them. That is also why we cannot measure accuracy; we evaluate clusters by internal metrics, stability and business usefulness. Choosing K does not make it supervised; K is a hyperparameter, not a label."

### 7.2 Is it deterministic?

A method is deterministic if the same input always gives the same output. K-means, as normally run, is **not**, and you should be able to say exactly **where** the randomness comes from.

1. **The starting centers are random.** Random initialization and k-means++ both pick starting points at random. Section 5.2 showed that different starts can end in different valleys of J, with very different results. This is the main source.
2. **Given the starting centers, the rest is deterministic.** The assignment step (nearest center) and the update step (mean) involve no randomness. So if you fix the starting centers, or fix the random seed (random_state in scikit-learn), you get the same result every time.
3. **Even identical results can carry different label numbers.** One run may call a group "cluster 0" and another run call the same group "cluster 2". This is called **label switching**. The grouping is identical; only the names differ. So to compare two runs, never check whether labels are equal; use a measure that ignores the names, like the Adjusted Rand Index.

A good extra point: if repeated runs with different seeds give genuinely **different groupings** (not just renamed ones), that is a signal. It usually means the clusters are not well separated, or K is wrong. Fixing the seed hides this; it does not fix it.

> **Interview question: "Is K-means deterministic?"**
>
> **Model answer:** "Not by default. The randomness comes from initialization: the starting centers are chosen randomly, and because the algorithm only finds a local optimum, different starts can end in different solutions. Once the starting centers are fixed, the assignment and update steps are fully deterministic, so fixing the random seed makes results reproducible. Two caveats: first, even the same grouping can come with permuted label numbers, so I compare runs with something like the Adjusted Rand Index, not label equality. Second, if different seeds give truly different groupings, that tells me the structure is weak or K is wrong; fixing the seed just hides that."

### 7.3 Hard or soft assignment?

K-means makes **hard** assignments: each point belongs 100% to exactly one cluster. A customer sitting exactly between two groups is still forced into one of them, and the output gives no hint that it was a close call.

**Soft** methods give each point a share in every cluster, for example "70% group A, 30% group B". The Gaussian Mixture Model (GMM) does this with probabilities; fuzzy C-means does it with membership weights. Soft assignment is useful when groups overlap or when you need to know how confident an assignment is.

Part 6 shows something surprising: K-means is exactly a special case of GMM, where the soft probabilities are pushed to become hard 0/1 choices.

> **Interview question: "What is the difference between hard and soft clustering? Which is K-means?"**
>
> **Model answer:** "Hard clustering puts each point in exactly one cluster; soft clustering gives each point a degree of membership in every cluster. K-means is hard: the assignment step picks only the nearest center, so a point midway between two centers is forced into one with no measure of uncertainty. GMM is the standard soft alternative: it gives each point a probability for each cluster, which helps when clusters overlap."

---

## 8. Self-check before Part 2

Answer these without looking back. If any one is shaky, reread the section in brackets.

1. Define n, d and K, and say which one you choose yourself. [1.2]
2. Write the K-means cost and say in words what it adds up. [2.1]
3. Give two reasons for squaring the distance. [2.1]
4. For the cluster {2, 4, 6}, compute the cost in the center view and in the pair view, and check they match. [2.3]
5. Why does minimizing within-cluster spread also maximize separation? [2.4]
6. For points 1, 2, 3, 100: what is the best center under squared cost, and under absolute cost? Which is more affected by 100, and why, in terms of "pulls"? [3]
7. Run Lloyd's algorithm by hand on 1, 3, 9, 11 with K = 2 and starting centers 1 and 3. [4.3]
8. Explain why the algorithm must stop, in three sentences. [5.1]
9. Draw a small example where it stops at a bad answer. [5.2]
10. Narrate the time complexity, step by step, defining every symbol. [6]
11. Where exactly does K-means' randomness come from, and what is label switching? [7.2]

<details>
<summary>Answers to the numeric ones</summary>

- **Q4.** Mean = 4. Center view: 4 + 0 + 4 = 8. Pair view: (2,4) → 4, (2,6) → 16, (4,6) → 4; sum 24; divided by 3 points = 8. ✓
- **Q6.** Squared: mean = 106/4 = 26.5. Absolute: any point between 2 and 3 is best (with an even count, the median is the whole middle interval); 2.5 is the usual choice. The mean moves a lot because the point at 100 pulls with strength proportional to its distance, 73.5 units, while each near point pulls with only about 24 to 26. Under absolute cost every point pulls equally, so 100 counts as just "one point on the right".
- **Q7.** Iteration 1: centers 1, 3, boundary 2 → {1} and {3, 9, 11} → new centers 1 and 23/3 ≈ 7.67. Iteration 2: boundary ≈ 4.33 → {1, 3} and {9, 11} → centers 2 and 10. Iteration 3: boundary 6, no change, stop. Final J = 1 + 1 + 1 + 1 = 4.

</details>

---

**Next: Part 2, Assumptions and failure modes.** Using the "one center + squared distance" idea from this part, we will derive exactly which kinds of data break K-means (unequal sizes, stretched groups, curved shapes, outliers, unscaled and categorical features), why each one breaks it, with pictures, and what to use instead.