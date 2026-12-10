# DoRA: Weight-Decomposed Low-Rank Adaptation

**Paper:** DoRA: Weight-Decomposed Low-Rank Adaptation  
**Authors:** Shih-Yang Liu et al.  
**Published:** ICML 2024

---

# 1. Motivation: Why was DoRA introduced?

To understand DoRA, we first need to understand a limitation that the authors investigated in standard LoRA.

The important question is:

**How does a fine-tuning method change the pretrained weights to adapt the model to a downstream task?**

We can study this by looking at two properties of a weight vector:

1. Magnitude — how large the vector is.
2. Direction — which direction the vector points in.

These two properties help us understand how the model modifies its pretrained weights during fine-tuning.

## 1.1 Revisiting standard LoRA

Suppose a pretrained model has a weight matrix:

\[
W_0\in\mathbb{R}^{d\times k}
\]

During fine-tuning, we want to obtain an updated weight matrix:

\[
W'=W_0+\Delta W
\]

In full fine-tuning, the entire weight update \(\Delta W\) can be learned.

LoRA instead approximates the update using two low-rank matrices:

\[
\Delta W=BA
\]

where:

\[
B\in\mathbb{R}^{d\times r}
\]

\[
A\in\mathbb{R}^{r\times k}
\]

Therefore:

\[
\boxed{W'=W_0+BA}
\]

The original weight matrix \(W_0\) remains frozen. Only \(A\) and \(B\) are trained.

The rank \(r\) is generally much smaller than the dimensions of the original weight matrix, reducing the number of trainable parameters.

## 1.2 Understanding magnitude and direction

Any nonzero vector can be represented using two properties:

- Its magnitude (length).
- Its direction (orientation).

For example:

\[
w_1=
\begin{bmatrix}
3\\
4
\end{bmatrix}
\qquad
w_2=
\begin{bmatrix}
6\\
8
\end{bmatrix}
\]

Their magnitudes are:

\[
\|w_1\|=\sqrt{3^2+4^2}=5
\]

\[
\|w_2\|=\sqrt{6^2+8^2}=10
\]

Their directions are identical because:

\[
w_2=2w_1
\]

The second vector is twice as large, but it points in the same direction.

Now consider:

\[
w_3=
\begin{bmatrix}
4\\
3
\end{bmatrix}
\]

Its magnitude is also 5, but its direction differs from \(w_1\).

Therefore, a vector can change in two different ways:

**Magnitude change:** Increase or decrease its length without changing its direction.

**Directional change:** Rotate the vector while keeping its magnitude unchanged.

It is also possible to change both simultaneously.

This distinction becomes important when fine-tuning pretrained weights.

## 1.3 How can an additive update change both properties?

Consider:

\[
w'=w_0+\Delta w
\]

Suppose:

\[
w_0=
\begin{bmatrix}
3\\
4
\end{bmatrix}
\]

and:

\[
\Delta w=
\begin{bmatrix}
1\\
0
\end{bmatrix}
\]

Then:

\[
w'=
\begin{bmatrix}
4\\
4
\end{bmatrix}
\]

The original magnitude was:

\[
\|w_0\|=5
\]

The updated magnitude is:

\[
\|w'\|=\sqrt{4^2+4^2}
=\sqrt{32}
\approx5.66
\]

The direction has also changed.

This demonstrates that an additive update can change magnitude and direction simultaneously.

But there is an important detail.

An additive update does not necessarily have to change both.

For example, an update parallel to the original vector can change its magnitude without changing its direction.

An infinitesimally small update perpendicular to the original vector changes its direction without changing its magnitude to first order.

So, mathematically, LoRA is not incapable of learning magnitude-only or direction-only changes.

**The limitation investigated by the DoRA paper is more subtle: LoRA represents both types of changes through the same low-rank additive parameterization. It does not explicitly provide separate trainable controls for magnitude and direction.**

Because the low-rank matrices jointly determine the update, the two effects can become coupled by the parameterization and the optimization process.

## 1.4 What evidence motivated DoRA?

The authors did not introduce DoRA simply because separating magnitude and direction sounds mathematically attractive.

They first investigated how full fine-tuning and LoRA actually change these two properties during training.

Their analysis decomposed the pretrained and fine-tuned weights into magnitude and direction, then measured how much each component changed relative to the pretrained weights.

They defined magnitude difference as:

\[
\Delta M^t=
\frac{1}{k}
\sum_{n=1}^{k}
\left|m_n^t-m_n^0\right|
\]

And directional difference as:

\[
\Delta D^t=
\frac{1}{k}
\sum_{n=1}^{k}
\left(
1-\cos(V_n^t,W_0^n)
\right)
\]

Here:

- \(m_n^0\): Initial magnitude of the \(n\)-th weight vector.
- \(m_n^t\): Magnitude after training step \(t\).
- \(V_n^t\): Updated directional vector.
- \(W_0^n\): Corresponding pretrained weight vector.
- \(\cos(\cdot,\cdot)\): Cosine similarity.

These measurements describe how much the magnitude and direction have changed.

### What did they observe?

In their VL-BART experiments, the authors found different relationships between magnitude changes and directional changes.

| Fine-tuning method | Correlation between \(\Delta M\) and \(\Delta D\) |
|---|---:|
| Full fine-tuning | -0.62 |
| Standard LoRA | +0.83 |
| DoRA | -0.31 |

Interpretation:

**LoRA: Positive correlation**

In the experimental setting, larger magnitude changes tended to accompany larger directional changes.

The two types of changes tended to move together.

**Full fine-tuning: Negative correlation**

The authors observed a different pattern. Larger changes in one component could be associated with smaller changes in the other.

This suggests more flexibility in how the two properties are adjusted.

**DoRA: Negative correlation**

DoRA produced a pattern closer to full fine-tuning than standard LoRA in this analysis.

### Why is this observation important?

Imagine two ways to adapt a pretrained weight:

- Increase its magnitude substantially while changing its direction very little.
- Change its direction substantially while changing its magnitude very little.

These are different adaptation patterns.

The paper's analysis suggests that full fine-tuning can exhibit more flexible combinations of these changes, whereas standard LoRA showed a more positively correlated pattern in the studied experiments.

DoRA was designed to provide more explicit control over these two properties.

**Important qualification:** These correlations are empirical observations from the paper's experiments. They are not mathematical laws. They do not establish that every LoRA model must have positive correlation or that every full fine-tuned model must have negative correlation.

Also, a negative correlation does not mean magnitude and direction are completely independent.

The observation is evidence motivating DoRA, not a proof that the two components must always behave in this way.

---

# 2. Core idea: Explicitly decompose magnitude and direction

DoRA uses weight decomposition to represent a weight matrix using two components:

1. Magnitude.
2. Direction.

The decomposition is:

\[
\boxed{
W=m\odot\frac{V}{\|V\|_c}
}
\]

Where:

- \(W\): Reconstructed weight matrix.
- \(m\): Magnitude vector.
- \(V\): Directional matrix.
- \(\|V\|_c\): Column-wise norm.
- \(\odot\): Element-wise multiplication with broadcasting.

The subscript \(c\) means normalization is performed column-wise in the paper's matrix convention.

For:

\[
W\in\mathbb{R}^{d\times k}
\]

the magnitude vector has shape:

\[
m\in\mathbb{R}^{1\times k}
\]

Each column has its own magnitude.

## 2.1 What does this decomposition achieve?

Consider one column vector:

\[
w=m\frac{v}{\|v\|}
\]

The normalized vector:

\[
\frac{v}{\|v\|}
\]

has unit magnitude.

Therefore:

\[
\left\|m\frac{v}{\|v\|}\right\|=|m|
\]

Assuming a positive magnitude, the final magnitude is controlled by \(m\).

The direction is controlled by the normalized vector \(v/\|v\|\).

This provides two explicit controls:

**Magnitude control**

Change \(m\), keeping the direction unchanged.

**Direction control**

Change \(v\), then normalize it, while keeping the final magnitude controlled by \(m\).

This is the main idea behind DoRA.

Notice that normalization is essential here.

Without normalization, changing \(v\) could change both its length and direction. Normalization removes the length change from the directional representation.

## 2.2 Does this mean magnitude and direction become completely independent?

No.

This distinction is important.

They are independently parameterized, but they are not completely independent in the final model.

The final weight is still:

\[
W=m\odot\frac{V}{\|V\|_c}
\]

Both components contribute to the same weight matrix.

The loss function depends on that final matrix, so the optimization of one component can interact with the other.

What DoRA provides is:

- A dedicated trainable magnitude parameter.
- A separately parameterized directional update.
- A normalization mechanism that prevents directional scaling from directly determining the final magnitude.

It does not remove every mathematical or optimization relationship between magnitude and direction.

---

# 3. Initialization: How does DoRA preserve pretrained knowledge?

DoRA must begin with the pretrained model's existing weights.

We do not want the decomposition to randomly change the model before fine-tuning starts.

Therefore, the initialization is:

\[
\boxed{m=\|W_0\|_c}
\]

\[
\boxed{V=W_0}
\]

Substitute these values into the decomposition:

\[
W=m\odot\frac{V}{\|V\|_c}
\]

We get:

\[
W=
\|W_0\|_c
\odot
\frac{W_0}{\|W_0\|_c}
\]

Therefore:

\[
\boxed{W=W_0}
\]

The pretrained weight is reconstructed exactly.

This is important because the model begins fine-tuning with the same effective weights it had before adaptation.

## 3.1 What is trainable and what is frozen?

This is where the notation can be confusing.

Initially:

\[
V=W_0
\]

The pretrained directional base \(V\) is frozen.

However, the effective directional component is updated using LoRA:

\[
V'=V+\Delta V
\]

And:

\[
\Delta V=BA
\]

Therefore:

\[
V'=W_0+BA
\]

The trainable parameters are:

\[
\boxed{m,\ A,\ B}
\]

The pretrained weight \(W_0\) remains frozen.

A useful way to remember this:

- \(W_0\): Frozen pretrained weight.
- \(V\): Frozen directional base initialized from \(W_0\).
- \(BA\): Trainable low-rank directional update.
- \(m\): Trainable magnitude vector.
- \(V'=V+BA\): Effective directional component.

---

# 4. DoRA formulation

Now combine the weight decomposition with the LoRA update.

Start with:

\[
W'=m\odot\frac{V'}{\|V'\|_c}
\]

The directional component is:

\[
V'=V+\Delta V
\]

Using LoRA:

\[
\Delta V=BA
\]

Since:

\[
V=W_0
\]

we obtain:

\[
\boxed{
W'=
m\odot
\frac{W_0+BA}{\|W_0+BA\|_c}
}
\]

This is the central DoRA equation.

The original paper writes the low-rank update as \(BA\); in an implementation, the usual LoRA scaling factor can be included in that update:

\[
\Delta V=\frac{\alpha}{r}BA
\]

## 4.1 Compare LoRA and DoRA

Standard LoRA:

\[
W'=W_0+\frac{\alpha}{r}BA
\]

DoRA:

\[
W'=
m\odot
\frac{W_0+\frac{\alpha}{r}BA}
{\left\|W_0+\frac{\alpha}{r}BA\right\|_c}
\]

The important difference is the parameterization.

In standard LoRA:

- The low-rank update directly changes the final weight.
- Magnitude and direction changes emerge from the same additive update.

In DoRA:

- The low-rank update modifies the directional component.
- The updated directional component is normalized.
- A separate trainable magnitude vector controls the final magnitude.

This provides more explicit control over the two properties.

## 4.2 LoRA initialization

DoRA uses the standard LoRA initialization strategy:

- \(A\): Kaiming-uniform initialization.
- \(B\): Zero initialization.

Therefore:

\[
BA=0
\]

At initialization:

\[
W'=
m\odot
\frac{W_0}{\|W_0\|_c}
\]

Since:

\[
m=\|W_0\|_c
\]

we obtain:

\[
\boxed{W'=W_0}
\]

The initial effective weight is exactly the pretrained weight.

---

# 5. Why can this parameterization improve optimization?

This is the most important mathematical part of DoRA.

We have established that DoRA gives magnitude and direction separate parameterizations.

But how does this affect the gradients?

To understand that, we need to study the gradient of the loss with respect to each component.

## 5.1 Simplify the notation

Consider one weight vector:

\[
w'=m\frac{v'}{\|v'\|}
\]

Let:

\[
g=\nabla_{w'}L
\]

Here, \(g\) is the gradient of the loss with respect to the effective weight vector.

We want to understand how this gradient affects:

1. The magnitude \(m\).
2. The directional component \(v'\).

## 5.2 Gradient with respect to direction

The gradient is:

\[
\boxed{
\nabla_{v'}L=
\frac{m}{\|v'\|}
\left(
I-\frac{v'v'^T}{\|v'\|^2}
\right)
\nabla_{w'}L
}
\]

Let's understand this equation.

It contains two operations.

### A. Gradient scaling

\[
\frac{m}{\|v'\|}
\]

This scales the incoming gradient according to the magnitude parameter and the norm of the directional vector.

### B. Gradient projection

\[
P=
I-\frac{v'v'^T}{\|v'\|^2}
\]

This is a projection matrix.

It removes the component of the gradient that is parallel to the current vector.

To understand why this matters, decompose the incoming gradient into two components:

\[
g=g_{\parallel}+g_{\perp}
\]

Where:

- \(g_{\parallel}\): Component parallel to the current weight vector.
- \(g_{\perp}\): Component perpendicular to the current weight vector.

The projection gives:

\[
Pg=g_{\perp}
\]

Therefore:

\[
\nabla_{v'}L=
\frac{m}{\|v'\|}g_{\perp}
\]

The directional component receives the perpendicular part of the gradient.

Why?

Because the directional component should learn how to change the orientation of the vector.

A gradient parallel to the vector primarily changes its length.

A gradient perpendicular to the vector changes its direction to first order.

The projection removes the radial component from the directional gradient.

### Geometric intuition

Imagine a vector represented by an arrow starting at the origin.

There are two possible movements:

**Radial movement**

Move along the same line as the current vector.

This changes its length without changing its direction.

**Tangential movement**

Move perpendicular to the current vector.

This changes its direction without changing its length to first order.

DoRA uses the projected gradient for the directional component.

The magnitude parameter handles the radial component.

This is the geometric intuition behind the gradient separation.

## 5.3 Gradient with respect to magnitude

The gradient with respect to \(m\) is:

\[
\boxed{
\nabla_mL=
\frac{\nabla_{w'}L\cdot v'}{\|v'\|}
}
\]

Let:

\[
u=\frac{v'}{\|v'\|}
\]

Then:

\[
\nabla_mL=g\cdot u
\]

This is the component of the incoming gradient along the current direction.

So:

- The magnitude gradient captures the radial component.
- The directional gradient receives the perpendicular component.

This is why the gradient equations are important.

They show that the two parameter groups receive different components of the loss gradient.

**Important:** The optimizer still uses the loss to update both components. They are not trained using two unrelated objectives.

## 5.4 Why is the projection mathematically useful?

Consider the projection matrix:

\[
P=I-uu^T
\]

where \(u\) is a unit vector.

It has the following property:

\[
Pu=0
\]

This means that any gradient component parallel to \(u\) is removed.

It also satisfies:

\[
P^T=P
\]

and:

\[
P^2=P
\]

These are the properties of an orthogonal projection matrix.

The directional gradient is therefore constrained to the tangent space perpendicular to the current direction.

This makes the directional update focus on changing orientation rather than directly changing the length.

The normalization then reconstructs a weight vector with the magnitude controlled by \(m\).

## 5.5 How does this gradient reach LoRA matrices?

Recall:

\[
V'=V+\Delta V
\]

and:

\[
\Delta V=BA
\]

Since:

\[
V'=V+\Delta V
\]

the chain rule gives:

\[
\nabla_{\Delta V}L=\nabla_{V'}L
\]

Therefore, the gradient transformation introduced by DoRA is passed to the low-rank directional update.

The LoRA matrices receive gradients through:

\[
\nabla_B L=
\nabla_{\Delta V}L A^T
\]

\[
\nabla_A L=
B^T\nabla_{\Delta V}L
\]

The exact orientation depends on the matrix multiplication convention.

The important point is:

**The directional gradient received by the LoRA update is the projected and scaled gradient, not simply the original weight gradient.**

This is how the weight decomposition influences the optimization of the low-rank matrices.

## 5.6 What does the paper say about gradient covariance?

The authors explain that the gradient scaling and projection contribute to aligning the gradient covariance matrix more closely with the identity matrix.

Why is that useful?

Gradient covariance describes how gradients vary together across different parameter dimensions.

Poor conditioning can make optimization difficult because:

- Some directions may have disproportionately large updates.
- Other directions may receive much smaller updates.
- Optimization can become less balanced.

Improving the conditioning of gradients can help optimization become more stable.

However, be precise about the claim:

The projection matrix does not magically make every gradient covariance matrix equal to the identity.

The paper's claim is that the scaling and projection effects contribute to better alignment under its analysis.

This is an optimization motivation, not a guarantee for every architecture, dataset, or training configuration.

---

# 6. How does DoRA differ from weight normalization?

DoRA uses a weight-decomposition idea related to weight normalization.

Both represent weights using magnitude and direction.

The important difference is how the components are initialized and trained.

In conventional weight normalization, magnitude and direction are generally learned as reparameterized components.

DoRA applies the decomposition to an existing pretrained weight.

Its initialization is:

\[
m=\|W_0\|_c
\]

\[
V=W_0
\]

Therefore, the pretrained weight is reconstructed exactly.

DoRA then:

- Keeps the pretrained directional base frozen.
- Learns magnitude directly.
- Uses LoRA to update direction.

This is important for parameter-efficient fine-tuning because the goal is to adapt a pretrained model without having to retrain the entire weight matrix.

---

# 7. Inference and merging

During training, DoRA uses:

\[
W'=
m\odot
\frac{W_0+BA}{\|W_0+BA\|_c}
\]

After training, we can calculate the resulting effective weight matrix:

\[
W_{\text{merged}}=
m\odot
\frac{W_0+BA}{\|W_0+BA\|_c}
\]

We then use this merged matrix directly during inference:

\[
y=W_{\text{merged}}x
\]

There is no need to separately calculate:

- The low-rank update \(BA\).
- The magnitude scaling.
- The normalization.

Therefore, DoRA can avoid additional inference latency compared with a merged LoRA model.

However, merging requires materializing the effective weight matrix.

If multiple adapters need to be switched dynamically, the serving strategy must account for adapter loading or merging.

---

# 8. Limitations and trade-offs

DoRA improves the flexibility of LoRA's parameterization, but it does not eliminate all limitations of parameter-efficient fine-tuning.

## 8.1 Additional trainable parameters

DoRA introduces a trainable magnitude vector in addition to the LoRA matrices.

Therefore, it has more trainable parameters than standard LoRA.

However, the magnitude vector is small compared with the original weight matrix.

## 8.2 Additional training computation

The decomposition and normalization introduce additional operations during training.

DoRA is therefore not computationally identical to standard LoRA during training.

The overhead depends on the architecture and implementation.

## 8.3 The directional update remains low-rank

DoRA still uses LoRA to update the directional component.

Therefore, the directional update is still constrained by the selected rank.

It does not become equivalent to full fine-tuning.

## 8.4 No guarantee of better performance

The original paper reports improvements over LoRA across several language and vision-language tasks.

However, this does not mean DoRA will always outperform LoRA.

Results depend on:

- The pretrained model.
- The downstream task.
- The rank.
- The target modules.
- The learning rate and other hyperparameters.
- The dataset and evaluation method.

## 8.5 Magnitude is not an importance score

This is an important conceptual distinction.

A larger magnitude does not automatically mean that a weight vector is more important to the model.

DoRA does not rank directions by importance or assign larger magnitudes to the most important ones.

The magnitude parameter simply controls the norm of the corresponding weight vector.

Its learned value is determined by optimization on the downstream task.

---

# 9. LoRA vs DoRA

| Property | Standard LoRA | DoRA |
|---|---|---|
| Weight representation | Additive low-rank update | Magnitude-direction decomposition |
| Magnitude change | Implicit through additive update | Explicit trainable magnitude |
| Direction change | Implicit through additive update | Low-rank directional update |
| Base pretrained weight | Frozen | Frozen |
| Trainable parameters | \(A,B\) | \(m,A,B\) |
| Normalization | No | Yes |
| Gradient behavior | Additive-update gradients | Scaled and projected directional gradients |
| Training overhead | Lower | Additional decomposition and normalization |
| Low-rank constraint | Yes | Yes, on directional update |
| Merging | Supported | Supported |
| Additional inference latency after merging | No separate adapter computation | No separate adapter computation |

---

# 10. Interview questions and answers

## Q1. What is DoRA?

DoRA stands for Weight-Decomposed Low-Rank Adaptation.

It extends LoRA by decomposing pretrained weights into magnitude and direction.

It learns magnitude through a separate trainable vector and uses LoRA for low-rank directional updates.

This provides a more flexible parameterization and can improve learning capacity and optimization stability.

## Q2. Why does DoRA separate magnitude and direction?

The DoRA paper investigates differences in how full fine-tuning and LoRA update the magnitude and direction of pretrained weights.

In its experiments, LoRA showed a positive correlation between magnitude and directional changes, whereas full fine-tuning showed a negative correlation.

This suggested that LoRA's low-rank additive parameterization may constrain the learning patterns of magnitude and direction.

DoRA introduces separate parameterizations to provide more flexibility.

## Q3. Can LoRA change magnitude without changing direction?

Yes.

For an individual weight vector, an additive update parallel to the original vector can change its magnitude without changing its direction.

The limitation is not that this is mathematically impossible.

The limitation investigated by DoRA is that magnitude and directional changes are represented through the same low-rank additive update, rather than having separate trainable controls.

## Q4. Does DoRA make magnitude and direction completely independent?

No.

They are separately parameterized, but both contribute to the final weight matrix and are optimized using the same loss function.

DoRA provides more explicit control; it does not eliminate all interactions between the two components.

## Q5. What does the normalization achieve?

Normalization ensures that the directional component has unit magnitude.

Therefore, the final magnitude is controlled by the trainable magnitude parameter.

Without normalization, modifying the directional component could also change the final magnitude.

## Q6. Why does DoRA use LoRA for directional updates?

Updating an entire directional matrix would require many trainable parameters.

DoRA uses a low-rank update:

\[
\Delta V=BA
\]

This retains the parameter-efficiency benefits of LoRA while allowing magnitude to be learned separately.

## Q7. Why is the directional gradient projected?

The projection removes the component parallel to the current weight vector.

The remaining gradient is perpendicular to the current direction and therefore changes its orientation to first order.

The magnitude parameter receives the radial component separately.

## Q8. Does DoRA have additional inference latency?

After merging the learned DoRA parameters into the effective weight matrix, it does not require separate magnitude scaling, normalization, or low-rank adapter computations during inference.

Therefore, it avoids additional inference latency compared with a merged LoRA model.

---

# 11. Final mental model

Remember DoRA in the following sequence:

1. Every nonzero weight vector can be represented using magnitude and direction.
2. Standard LoRA can change both through an additive low-rank update.
3. The DoRA paper empirically observes different magnitude-direction learning patterns in LoRA and full fine-tuning.
4. LoRA's low-rank additive parameterization does not explicitly control magnitude and direction separately.
5. DoRA decomposes the pretrained weight into magnitude and direction.
6. The pretrained directional base remains frozen, while LoRA learns a low-rank directional update.
7. A separate trainable magnitude vector controls the final magnitude.
8. Normalization ensures that changing the directional component does not directly determine the final magnitude.
9. The gradient analysis shows that the directional gradient is scaled and projected, while magnitude receives the radial component.
10. The effective weight can be merged before inference.

**The central idea:**

DoRA does not make LoRA capable of doing something mathematically impossible before. Instead, it changes how the fine-tuning update is parameterized and optimized, giving magnitude and direction separate controls while retaining a low-rank constraint on directional learning.