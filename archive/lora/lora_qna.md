From Lora paper: 
Q1: Why a weight update can be represented using two smaller matrices.
answer: LoRA is based on the hypothesis that weight updates during model adaptation have a low intrinsic rank. This means that although the original weight matrix can be very large, the task-specific update can often be approximated using a much smaller number of independent directions.

Instead of directly learning a full weight update matrix \(\Delta W\), LoRA factorizes it into two smaller matrices:
\[
\Delta W = BA
\]

where \(B\) has dimensions \(d\times r\), and \(A\) has dimensions \(r\times k\), with \(r\) much smaller than \(d\) and \(k\).

This significantly reduces the number of trainable parameters while retaining the ability to adapt the pretrained model.


Q2: Why the original model weights remain frozen.
Answer: In LoRA, the pretrained model weights are frozen to avoid updating the entire model during fine-tuning.
Instead, we introduce trainable low-rank matrices A and B, which learn the task-specific weight updates.
Since the original weights don't require gradients or optimizer states, we significantly reduce training memory and the number of trainable parameters.
However, gradients can still propagate through frozen layers when required to train earlier components.

Q3: What rank \(r\) represents.
answer: Rank \(r\) determines the maximum rank of the weight update that LoRA can learn.
It controls the number of independent directions available for task-specific adaptation.
A higher rank provides more adaptation capacity but also increases the number of trainable parameters and memory requirements.
Therefore, rank is an important trade-off between model adaptability and computational efficiency.

Q4: Why the update is scaled using alpha.
Answer: LoRA uses alpha as a scaling hyperparameter to control the magnitude of the learned low-rank update.

The standard scaling factor is alpha divided by rank:
\[
s=\frac{\alpha}{r}
\]

The effective weight matrix becomes:
\[
W=W_0+\frac{\alpha}{r}BA
\]

Alpha is not the learning rate. The learning rate controls the optimizer's updates to A and B, whereas alpha controls how strongly their resulting update contributes to the model's forward computation.

Q5: Why LoRA can be merged into the original weights.
Answer: LoRA can be merged into the original model weights because the adapter contribution is a linear weight update.

During inference, instead of separately computing the original linear transformation and the adapter transformation, we can combine them into a single weight matrix:
\[
W_{\text{merged}} =
W_0+\frac{\alpha}{r}BA
\]

This eliminates the additional adapter computation and avoids introducing separate adapter-related inference latency.

The advantage is that we can retain the original model architecture and perform inference using the merged weights.

Q6: What rank deficiency tells us about model adaptation.
Answer: Rank deficiency suggests that the weight updates required for adapting a pretrained model may occupy a relatively low-dimensional subspace compared with the full parameter space.
In other words, although a weight matrix can have thousands of dimensions, useful task-specific adaptation may require changes along only a relatively small number of independent directions.
This observation motivates LoRA, which approximates the weight update using two smaller matrices instead of directly learning a full weight update matrix.

The LoRA mental model
1. Observation: Low intrinsic rank
   
   Fine-tuning weight updates can often be approximated using fewer independent directions.
2. Solution: Matrix factorization
   
   Represent the update as two smaller matrices:
   \[
   \Delta W=BA
   \]
3. Efficiency: Freeze original weights
   
   Train only A and B, reducing trainable parameters and optimizer-state memory.
4. Capacity: Choose rank r
   
   Rank determines the maximum rank of the learned update.
5. Magnitude: Apply alpha
   
   Scale the update using \(\alpha/r\) in standard LoRA.
6. Inference: Merge weights
   
   Combine the update with original weights to eliminate separate adapter computation.



----
1. Why is matrix A initialized randomly while matrix B is initialized to zero in the original LoRA implementation?
answer: LoRA initializes matrix A randomly and matrix B to zero for two important reasons.

First, initializing B to zero ensures that the initial weight update is zero:
\[
\Delta W=BA=0
\]

Therefore, the adapted model initially behaves exactly like the pretrained model.

Second, random initialization of A allows B to receive a nonzero gradient during the first backward pass:
\[
\frac{\partial L}{\partial B}
=
\frac{\alpha}{r}
\frac{\partial L}{\partial y}(Ax)^T
\]

Since A is randomly initialized, \(Ax\) is generally nonzero.

If both A and B were initialized to zero, both matrices would receive zero gradients, preventing learning from starting.

After B starts updating, A also begins receiving gradients.
Interview follow-up you should be ready for: Why does A not receive gradients in the first step?

Because the gradient of A is proportional to \(B^T\), and B is initialized to zero.

Q: Why does LoRA reduce optimizer memory but not necessarily activation memory?
answer: LoRA primarily reduces optimizer memory because the pretrained model weights are frozen and only the low-rank matrices A and B are trainable.
For example, with Adam, we need to maintain optimizer states such as first and second moment estimates for trainable parameters. In full fine-tuning, these states are maintained for the entire model, whereas in LoRA they are maintained only for the adapter parameters.
Activation memory is different because we still need to perform forward and backward computations through the model to train the adapters.
Therefore, LoRA does not eliminate activation memory. It can reduce some activation storage requirements, but it also introduces additional adapter computations and intermediate activations.
Remember: LoRA primarily saves gradient and optimizer-state memory, not necessarily all training memory.


Q: Why do we commonly apply LoRA to attention projections such as Q and V?
answer: LoRA is commonly applied to query and value projections because they influence two important aspects of attention.
The query projection determines how tokens interact with other tokens by influencing attention scores, while the value projection determines what information is aggregated using those attention scores.
Adapting these projections provides an efficient way to modify attention behavior without updating the complete model.
However, this is a practical design choice rather than a strict requirement. LoRA can also be applied to key, output and feed-forward projections depending on the model architecture and task.


Q: What happens when we increase rank from 8 to 64?
answer: Increasing rank from 8 to 64 increases the maximum rank of the LoRA weight update, providing more capacity to learn task-specific adaptations.

However, the number of trainable parameters also increases linearly with rank:
\[P=r(d+k)\]

Therefore, increasing rank from 8 to 64 increases the adapter parameters by eight times.

This does not guarantee better downstream performance because the actual weight update may have a much lower effective rank than the configured rank. Additional capacity may also be unnecessary for the task and can increase computational and memory requirements.


Q: Why can increasing rank sometimes fail to improve downstream task performance?
answer: Increasing rank provides more capacity for learning task-specific weight updates, but it does not necessarily improve downstream performance.
If the task can be adequately represented using a low-rank update, increasing rank further may provide little additional benefit.
Additionally, higher rank increases the number of trainable parameters, which can increase the risk of overfitting, particularly when the training dataset is small or noisy.
This is related to the bias-variance trade-off: insufficient rank may limit adaptation capacity, whereas unnecessarily high rank can increase model complexity without improving generalization.
Therefore, rank should be selected empirically using validation performance rather than assuming that higher rank is always better

Q: What is the difference between LoRA and full fine-tuning?
answer: Full fine-tuning updates all the trainable parameters of a pretrained model using the downstream task dataset.
LoRA, on the other hand, freezes the original pretrained weights and introduces small trainable low-rank matrices that learn task-specific weight updates.
This significantly reduces the number of trainable parameters, gradient memory and optimizer-state memory, making fine-tuning more computationally and memory efficient.
After training, the adapter weights can optionally be merged into the original model weights, eliminating the additional adapter computation during inference.
LoRA can achieve performance comparable to full fine-tuning on many tasks, although the actual performance depends on the task and configuration.

---

Think of it as two separate operations:
1. Information selection: Q and K determine how much attention each token receives.
2. Information aggregation: Attention weights determine how much information from V is aggregated.


Q: If we modify Q but keep K unchanged, what exactly changes in the attention mechanism?
answer: Modifying the query projection while keeping the key projection frozen changes the query representations generated from the input tokens.

Since attention scores are calculated using the dot product between Q and K, changing Q changes the attention distribution even though K remains unchanged.

This allows the model to learn different attention patterns and modify which tokens it focuses on.

The key representations remain fixed, so the adaptation is limited to changing how queries interact with the existing key representations.
Let's assume:
\[
Q'=Q+\Delta Q
\]

K remains unchanged:
\[
K'=K
\]

The new attention scores become:
\[
S'=\frac{(Q+\Delta Q)K^T}{\sqrt{d_k}}
\]

Expanding:
\[
S'=
\frac{QK^T}{\sqrt{d_k}}
+
\frac{\Delta QK^T}{\sqrt{d_k}}
\]

Therefore:
\[
\Delta S=\frac{\Delta QK^T}{\sqrt{d_k}}
\]

This is the important observation.

Even though K remains unchanged, modifying Q changes the similarity scores between queries and keys.

The model can change which tokens it attends to without modifying the key representations.


Q: If we modify V but keep Q and K unchanged, what exactly changes in the attention mechanism?
answer: 
What actually happens?
Suppose:
\[
V'=V+\Delta V
\]

Q and K remain unchanged.

Our attention weights remain unchanged:
\[
A=Softmax\left(\frac{QK^T}{\sqrt{d_k}}\right)
\]

But the output becomes:
\[
O'=A(V+\Delta V)
\]

Expanding:
\[
O'=AV+A\Delta V
\]

Therefore:
\[
\Delta O=A\Delta V
\]

This tells us something important:

The model selects information in exactly the same way, but changes what information is passed forward from each selected token.
Modifying the value projection while keeping Q and K frozen does not change the attention scores or attention distribution.

However, it changes the value representations that are aggregated using those attention weights.

Therefore, the model continues attending to the same tokens but can learn to transform the information contributed by those tokens.

This is useful when the existing attention patterns are sufficient, but the model needs to adapt how information is represented or passed forward.


Q: If we modify both Q and V, can the model learn something that it couldn't learn by modifying only Q or only V?
answer: Mathematical explanation
When both Q and V are adapted:
\[
Q'=Q+\Delta Q
\]

\[
V'=V+\Delta V
\]

K remains unchanged.

The new output becomes:
\[
O'=
Softmax\left(
\frac{(Q+\Delta Q)K^T}{\sqrt{d_k}}
\right)(V+\Delta V)
\]

Now two things can happen simultaneously:
1. The attention distribution changes because Q changes.
2. The information being aggregated changes because V changes.
This provides two complementary adaptation mechanisms.
Your example, corrected
Suppose a token needs to extract contextual information from another token.

With Q adaptation, it can learn to assign a different attention score to that token.

With V adaptation, it can learn to change the information that the selected token contributes.

Together, these allow the model to learn both:
- Where to look.
- What information to extract.
One important nuance: modifying both doesn't guarantee better performance than modifying only Q or V. It provides greater flexibility, but the actual benefit depends on the task and training data.
Interview-ready answer
Yes. Adapting both Q and V provides two complementary forms of adaptation.

Modifying Q changes the attention distribution by changing how tokens interact with existing key representations.

Modifying V changes the information contributed by tokens after attention weights have been calculated.

When both are adapted, the model can simultaneously learn new attention patterns and modify the information being aggregated.

This provides greater adaptation flexibility than modifying only Q or V, although it does not guarantee better downstream performance

---

Q: Why do we need to calculate gradients for both A and B? Why can't we simply train B while keeping A frozen?
answer: Both A and B are trainable because they jointly determine the low-rank weight update.

The gradient of B depends on A, while the gradient of A depends on B.

If only B is trained, the input projection produced by A remains fixed. The model can learn how to transform this fixed representation but cannot adapt the input projection itself.

Training both matrices allows the model to jointly learn the input and output transformations of the low-rank update.
When both A and B are trainable:
- A learns which input features should be represented in the low-rank space.
- B learns how those features should contribute to the output update.


Q: If the original weights \(W_0\) are frozen, why might we still need to perform backpropagation through the original model layers?
answer: Freezing the original weights means we don't calculate their parameter gradients or update them using the optimizer.

However, we still need to propagate gradients through frozen layers to train adapters located in earlier layers.

For a frozen linear transformation, the input gradient still depends on the transpose of its weight matrix:
\[
\frac{\partial L}{\partial x}=W_0^T\frac{\partial L}{\partial y}
\]

Therefore, frozen layers participate in backpropagation even though their parameters remain unchanged.

Remember this distinction: We freeze parameter updates, not gradient propagation. 


Q: Suppose we freeze both \(W_0\) and A, and train only B. What limitation might this introduce compared with training both A and B?
answer: If we freeze A and train only B, the model can still learn task-specific updates, but its adaptation capacity is constrained.

A determines how the input is projected into the low-dimensional space. If A is frozen, this input projection cannot adapt to the downstream task.

Only B can learn how to transform the fixed projected representation into the output update.

Training both A and B allows the model to learn both the input projection and output transformation, providing greater flexibility for task-specific adaptation.





What happens to A and B during the first optimizer step, given that B starts at zero?
answer: LoRA initializes A randomly and B to zero so that the initial adapter contribution is zero. During the first backward pass, the gradient of A is zero because it depends on B, which is zero. The gradient of B is generally nonzero because A is randomly initialized. Consequently, the first optimizer step updates B while A remains unchanged. In subsequent steps, both matrices can receive gradients.


How learning rate and alpha interact, and why they are not interchangeable.
answer: Learning rate controls how much the optimizer updates the trainable LoRA parameters, whereas alpha controls the scaling of the learned low-rank update when combined with the frozen weights. They are not interchangeable because one affects optimization dynamics and the other affects the adapter's contribution to the model. However, alpha also influences gradient magnitudes during training.


Why LoRA training can behave differently when changing rank while keeping alpha constant.
answer: 
There are three important consequences:
1. Adapter capacity increases: A and B have more trainable parameters and can represent higher-rank updates.
2. Adapter contribution is scaled down: With fixed alpha, increasing rank reduces \(\alpha/r\).
3. Optimization dynamics change: The scaling factor also affects gradients, potentially changing how quickly A and B learn.

How can we address this?
One approach is to increase alpha proportionally with rank, keeping \(\alpha/r\) constant.

Another approach is Rank-Stabilized LoRA (rsLoRA), which uses:
\[
s=\frac{\alpha}{\sqrt r}
\]

This changes how scaling behaves as rank increases and can make higher-rank LoRA training more stable.

Interview-ready answer:

In standard LoRA, the scaling factor is alpha divided by rank. Therefore, if rank increases while alpha remains constant, the adapter has greater representational capacity but its contribution is scaled down. This also changes gradient magnitudes and optimization dynamics. Consequently, increasing rank does not guarantee better performance. rsLoRA addresses the rank-dependent scaling issue by using alpha divided by the square root of rank.

---

Question 1: Suppose you use standard LoRA with rank 16 and alpha 32. Then you increase rank to 64 and alpha remains 32.
answer: Increasing rank from 16 to 64 increases the adapter's representational capacity and trainable parameters fourfold. However, with standard LoRA and fixed alpha, the scaling factor decreases from 2 to 0.5. This changes the magnitude of the adapter contribution and its gradient signal. Consequently, the additional capacity may not be utilized as effectively as expected, so higher rank does not guarantee better fine-tuning performance.

Question 2: Suppose you use rsLoRA with rank 16 and alpha 32. You increase rank to 64 while keeping alpha constant.
answer:  rsLoRA replaces the standard \(\alpha/r\) scaling with \(\alpha/\sqrt r\). When rank increases from 16 to 64 with alpha fixed at 32, the scaling factor decreases from 8 to 4 rather than from 2 to 0.5. This reduces the unfavorable rank-dependent scaling behavior identified in standard LoRA and makes higher-rank adapters more practical to explore.