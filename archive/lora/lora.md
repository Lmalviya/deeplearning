Paper: Lora: low rank adaptation of large language models

Abstract:
LoRA, which freezes the pre￾trained model weights and injects trainable rank decomposition matrices into each
layer of the Transformer architecture, greatly reducing the number of trainable pa￾rameters for downstream tasks.

Compared to GPT-3 175B fine-tuned with Adam,
LoRA can reduce the number of trainable parameters by 10,000 times and the
GPU memory requirement by 3 times

Introduction:
We hypothesize that the
change in weights during model adaptation also has a low “intrinsic rank”, leading to our proposed
Low-Rank Adaptation (LoRA) approach. LoRA allows us to train some dense layers in a neural
network indirectly by optimizing rank decomposition matrices of the dense layers’ change during
adaptation instead, while keeping the pre-trained weights frozen

Lora Possesses several key advantages:
1. A pre-trained model can be shared and used to build many small LoRA modules for dif￾ferent tasks. We can freeze the shared model and efficiently switch tasks by replacing the
matrices A and B, reducing the storage requirement and task-switching over￾head significantly.
2. LoRA makes training more efficient and lowers the hardware barrier to entry by up to 3
times when using adaptive optimizers since we do not need to calculate the gradients or
maintain the optimizer states for most parameters. Instead, we only optimize the injected,
much smaller low-rank matrices.
3. Our simple linear design allows us to merge the trainable matrices with the frozen weights
when deployed, introducing no inference latency compared to a fully fine-tuned model, by
construction.

Low-Rank Parameterized Update metrices
The weight matrices in these layers typically have full-rank. When adapting to a specific task
Aghajanyan et al. show that the pre-trained language models have a low "instrisic dimension"
and can still
learn efficiently despite a random projection to a smaller subspace.

Inspired by this, we hypothe￾size the updates to the weights also have a low “intrinsic rank” during adaptation. For a pre-trained
weight matrix W0 ∈ R
d×k
, we constrain its update by representing the latter with a low-rank de￾composition W0 + ∆W = W0 + BA, where B ∈ R
d×r
, A ∈ R
r×k
, and the rank r  min(d, k).
During training, W0 is frozen and does not receive gradient updates, while A and B contain trainable
parameters. Note both W0 and ∆W = BA are multiplied with the same input, and their respective
output vectors are summed coordinate-wise. For h = W0x, our modified forward pass yields:
h = W0x + ∆W x = W0x + BAx 

We use a random Gaussian initialization for A and
zero for B, so ∆W = BA is zero at the beginning of training. We then scale ∆W x by α
r
, where α
is a constant in r. When optimizing with Adam, tuning α is roughly the same as tuning the learning
rate if we scale the initialization appropriately. As a result, we simply set α to the first r we try
and do not tune it. This scaling helps to reduce the need to retune hyperparameters when we vary
r.

In other words, as we increase the number of trainable parameters  training LoRA roughly converges
to training the original model, while adapter-based methods converges to an MLP and prefix-based
methods to a model that cannot take long input sequences.

When deployed in production, we can explicitly compute and
store W = W0 + BA and perform inference as usual. Note that both W0 and BA are in R
d×k
.
When we need to switch to another downstream task, we can recover W0 by subtracting BA and
then adding a different B0A0
, a quick operation with very little memory overhead.  Critically, this guarantees that we do not introduce any additional latency during inference compared to a fine-tuned
model by construction.

We perform a sequence of empirical studies to answer the following questions:
1. Given a parameter
budget constraint, which subset of weight matrices in a pre-trained Transformer should we adapt to maximize downstream performance?
2. Is the “optimal” adaptation matrix ∆W really rank￾deficient? If so, what is a good rank to use in practice?
3. What is the connection between ∆W and W? Does ∆W highly correlate with W? How large is ∆W comparing to W?


Note that putting all the parameters in ∆Wq or ∆Wk results in significantly lower performance,
while adapting both Wq and Wv yields the best result. This suggests that even a rank of four
captures enough information in ∆W such that it is preferable to adapt more weight matrices than
adapting a single type of weights with a larger rank.

 surprisingly, LoRA already performs competitively with a very small r (more
so for {Wq, Wv} than just Wq). This suggests the update matrix ∆W could have a very small
“intrinsic rank”.
To further support this finding, we check the overlap of the subspaces learned by
different choices of r and by different random seeds. We argue that increasing r does not cover a
more meaningful subspace, which suggests that a low-rank adaptation matrix is sufficient

Subspace similarity between different r. Given Ar=8 and Ar=64 which are the learned adapta￾tion matrices with rank r = 8 and 64 using the same pre-trained model, we perform singular value
decomposition and obtain the right-singular unitary matrices UAr=8 and UAr=64 

Since both Ar=8 and Ar=64 are learned using the same pre-trained model,
the top singular-vector directions of Ar=8 and Ar=64 are the most useful, while other directions
potentially contain mostly random noises accumulated during training. Hence, the adaptation matrix
can indeed have a very low rank.

HOW DOES THE ADAPTATION MATRIX ∆W COMPARE TO W ?
To answer these questions, we project W onto the r-dimensional subspace of ∆W by comput￾ing U
>W V >, with U/V being the left/right singular-vector matrix of ∆W.
We draw several conclusions
1. ∆W has a stronger correlation with W compared
to a random matrix, indicating that ∆W amplifies some features that are already in W.
2. instead of repeating the top singular directions of W, ∆W only amplifies directions that are not
emphasized in W.
3. the amplification factor is rather huge: 21.5 ≈ 6.91/0.32 for r = 4. for why r = 64 has a smaller amplification factor. 
Importent Conclusion: This suggests that the low-rank adaptation matrix potentially amplifies the important features for specific downstream tasks that were learned but not emphasized in the general pre-training model.