# Rank-Stabilized LoRA (rsLoRA)

**Paper:** *A Rank Stabilization Scaling Factor for Fine-Tuning with LoRA*

## 1. Motivation

Standard LoRA represents the weight update using two low-rank matrices:

\[
W'=W_0+\frac{\alpha}{r}BA
\]

Here, \(r\) is the adapter rank and \(\alpha/r\) is the scaling factor.

Increasing rank provides greater representational capacity because the adapter can represent higher-rank weight updates. However, standard LoRA simultaneously decreases the scaling factor as rank increases.

This creates an undesirable interaction between adapter capacity and learning dynamics. The theoretical analysis in the rsLoRA paper shows that conventional scaling can make the adapter's gradient behavior increasingly unfavorable at higher ranks.

## 2. Proposed solution

The paper introduces Rank-Stabilized LoRA (rsLoRA), which changes the scaling factor from:

**Standard LoRA:**

\[
s=\frac{\alpha}{r}
\]

**rsLoRA:**

\[
s=\frac{\alpha}{\sqrt r}
\]

The resulting weight update is:

\[
W'=W_0+\frac{\alpha}{\sqrt r}BA
\]

The key idea is to use square-root scaling rather than linear rank scaling.

## 3. Why square-root scaling?

Under the assumptions in the paper's theoretical analysis, the combined contributions of rank components exhibit rank-dependent magnitude and variance.

For suitably independent contributions, variance can grow proportionally to \(r\), while standard deviation grows proportionally to \(\sqrt r\).

Dividing by \(\sqrt r\) compensates for this rank-dependent growth and stabilizes the relevant learning dynamics.

This does not mean every trained adapter's update magnitude is guaranteed to follow exactly this relationship. It is a theoretical motivation based on the paper's assumptions.

## 4. Benefits

- Makes higher-rank LoRA adapters more practical to train.
- Reduces the unfavorable rank-dependent scaling behavior of standard LoRA.
- Allows a more useful compute/performance trade-off by exploring larger ranks.
- Can improve fine-tuning performance when additional adapter capacity is useful.
- Does not require changing the basic LoRA architecture.

## 5. Training vs inference implications

**Training:**
- Higher rank increases trainable parameters.
- Training computation and memory requirements increase.
- rsLoRA uses a scaling rule intended to make higher ranks more effective.

**Inference:**
- LoRA weights can be merged into the frozen pretrained weights.
- After merging, the model does not need a separate LoRA matrix multiplication.
- Larger rank does not necessarily increase merged inference computation, although it increases storage for the merged weights.

If adapters remain unmerged, higher rank increases adapter inference computation.

## 6. Limitations and considerations

- rsLoRA does not guarantee that a higher rank improves every task.
- Larger ranks still require more training resources.
- Overfitting and dataset limitations remain relevant.
- Rank, alpha, learning rate, target modules and dataset quality must still be evaluated.
- The square-root scaling is not a substitute for proper hyperparameter tuning.

## 7. Key comparison

| Property | Standard LoRA | rsLoRA |
|---|---|---|
| Scaling | \(\alpha/r\) | \(\alpha/\sqrt r\) |
| Architecture | Low-rank adapters | Same |
| Higher-rank behavior | Scaling decreases as \(1/r\) | Scaling decreases as \(1/\sqrt r\) |
| Trainable parameters | \(r(d+k)\) | \(r(d+k)\) |
| Training compute | Increases with rank | Increases with rank |
| Merged inference | No separate adapter computation | No separate adapter computation |

## 8. Main takeaway

rsLoRA addresses the unfavorable interaction between rank and scaling in standard LoRA. By replacing \(\alpha/r\) with \(\alpha/\sqrt r\), it stabilizes the relevant learning dynamics and makes it more practical to use higher-rank adapters to trade additional training resources for potentially better fine-tuning performance.