paper: ADALORA: ADAPTIVE BUDGET ALLOCATION FOR
PARAMETER-EFFICIENT FINE-TUNING

low-rank increments. These methods often evenly distribute the budget
of incremental updates across all pre-trained weight matrices, and overlook the
varying importance of different weight parameters. As a consequence, the finetuning performance is suboptimal.
To bridge this gap, we propose AdaLoRA,
which adaptively allocates the parameter budget among weight matrices according
to their importance score. 

LoRA still has limitations as it prespecifies the rank r of each incremental matrix ∆ identical. This
ignores the fact that the importance of weight matrices varies significantly across modules and layers
when fine-tuning pre-trained models.

How can we allocate the parameter budget adaptively according to importance
of modules to improve the performance of parameter-efficient fine-tuning?
To answer this question, we propose a new method AdaLoRA (Adaptive Low-Rank Adaptation),
which dynamically allocates the parameter budget among weight matrices during LoRA-alike finetuning, Specifically, AdaLoRA adjusts the rank of incremental matrices to control their budget.

Critical incremental matrices are assigned with high rank such that they can capture more fine-grained
and task-specific information. Less importance ones are pruned to have lower rank to prevent
overfitting and save the computational budget.

Most of them directly compute singular value decomposition (SVD) of a matrix and
then truncate the smallest singular values. Such an operation can manipulate the rank explicitly
and, more importantly, minimize the difference between the resulting matrix and the original matrix.

However, for fine-tuning large models, it becomes prohibitively expensive to iteratively apply SVD
for a large number of high-dimensional weight matrices. 
Therefore, instead of computing SVD
exactly, we parameterize ∆ as ∆ = PΛQ to mimic SVD. The diagonal matrix Λ contains singular
values while the orthogonal matrices P and Q represent left/right singular vectors of ∆. To regularize
the orthogonality of P and Q, an additional penalty is added to training loss. Such a parameterization
avoids the intensive computations of SVD. Besides, another advantage is that we only need to drop the
unimportant singular values while the singular vectors are maintained. This preserves the possibility
of future recovery and stabilizes the training.

Based on our SVD parameterization, AdaLoRA dynamically adjusts the rank of ∆ = PΛQ by
importance scoring. Specifically, we divide the incremental matrix PΛQ into triplets, where each
triplet Gi contains the i-th singular value and the corresponding singular vectors. To quantify the
importance of triplets, we propose a novel importance metric, which takes account of the contribution
of every entry in Gi
to the model performance.

Based on our SVD parameterization, AdaLoRA dynamically adjusts the rank of ∆ = PΛQ by
importance scoring. Specifically, we divide the incremental matrix PΛQ into triplets, where each
triplet Gi contains the i-th singular value and the corresponding singular vectors. 

To quantify the importance of triplets, we propose a novel importance metric, which takes account of the contribution of every entry in Gi to the model performance.

 In particular, we start from an initial parameter
budget, which is slightly higher than the final budget, and then gradually reduce it until matching
the target. Such a scheduler can improve the training stability and model performance.

P ∈ R^{d_1×r} and Q ∈ R^{r×d_2}
represent the left/right singular vectors

Gi = {P∗i, λi, Qi∗} as the triplet containing the i-th singular value

Λ is initialized with zero while P and Q adopt a random Gaussian initialization to ensure ∆ = 0 at the beginning of training.
To enforce the
orthogonality of P and Q, i.e., P
⊤P = QQ⊤ = I, we utilize the following regularizer:
R(P, Q) = ∥P^⊤ * P − I∥^2_F + ∥Q*Q^⊤ − I∥^2_F

In our method, Λ is iteratively pruned to adjust the rank after each gradient decent step. one can directly compute SVD for every ∆ to manipulate singular values. The
computational complexity, however, is O(min(d1, d2)d1d2).

We remark that one can also apply structured pruning to LoRA to control the rank (i.e., prune BA
doublet-wise in (1)), whereas it has the following disadvantages. First, when a doublet is measured as
unimportant, we have to prune all of its elements. It makes scarcely possible to reactivate the pruned
doublets as their entries are all zeroed out and not trained. In contrast, AdaLoRA only masks out
the singular values based on (3) while the singular vectors are always maintained. It preserves the
potential of future recovery for the triplets dropped by mistake. Second, A and B of LoRA are not
orthogonal, meaning the doublets can be dependent with each other. Discarding the doublets can
incur larger variation from the original matrix than truncating the smallest singular values. Therefore,
the incremental matrices are often altered dramatically after each step of rank allocation, which
causes training instability and even hurts generalization. To demonstrate this point, we present an
ablation study in Section 4.4, which compares AdaLoRA with structured pruning for LoRA.

we have to design a new metric as the triplets are discarded group-wise. Every entry’s
sensitivity ought to be considered and properly combined to quantify the overall contribution of the
triplet to model performance. Therefore, we propose a newly-designed importance metric in account
of both the singular value and vectors in triplet Gk,i:
S_{k,i} = s(\lambda_{k,i}) + \frac{1}{d_1} \sum_{j=1}^{d_1} s(P_{k,ji}) + \frac{1}{d_2} \sum_{j=1}^{d_2} s(Q_{k,ij})

where we calculate the mean importance of Pk,∗i and Qk,i∗ such that Sk,i does not scale with the
number of parameters in Gk,i. Here s(·) is a specific importance function for single entries. We can
adopt the sensitivity for s(·), which is defined as the magnitude of the gradient-weight product:
I(wij ) = |wij∇wijL|,
where wij is any trainable parameter. 

[partially complete, search web if needed but whatever information added already cover a lot of things]

Q 1: Why does AdaLoRA use singular values to control the importance of each low-rank component instead of simply pruning individual elements of A and B?
answer: AdaLoRA uses singular-value triplets because they provide a meaningful unit for measuring and pruning low-rank components. Instead of pruning arbitrary elements of A and B, it can suppress an entire rank-one component by setting its singular value to zero. This provides structured rank reduction and allows the model to retain the corresponding singular vectors for potential future use.

Your computational-cost observation is valid, but don't make it the primary explanation. The central reason is importance-based structured rank allocation.

Q2: One interesting distinction to explore: if a triplet's singular value becomes zero, does that mean its P and Q vectors stop receiving gradients? Think about the forward and backward passes separately.
answer: Setting a singular value to zero removes a rank component from the forward computation. It also makes the gradients of its associated singular vectors zero through that component, but the singular value itself can still receive a nonzero gradient.

This is a stronger explanation than simply saying AdaLoRA preserves vectors for future use.

Q: If the singular value has a nonzero gradient even when its current value is zero, why might AdaLoRA still need an explicit adaptive budget-allocation and pruning mechanism rather than relying on ordinary gradient descent to decide which components should become active?
answer: "Gradient descent alone doesn't perform global rank-budget allocation. It optimizes the current loss, whereas AdaLoRA needs to estimate the relative importance of rank components across different weight matrices and enforce a target parameter budget. It uses importance-based pruning and an adaptive budget schedule to retain capacity where it's most useful."

Your conceptual takeaway: Gradient descent answers how should active parameters change? AdaLoRA's allocation mechanism answers which rank components should receive the limited parameter budget?

Q: how AdaLoRA gradually changes its rank budget during training, rather than pruning components all at once.
answer: [write the answer]