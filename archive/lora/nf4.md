# QLoRA: 4-bit NormalFloat (NF4) Quantization

> **Main idea:** NF4 is a 4-bit quantization data type designed for weights that approximately follow a zero-centred normal distribution. Instead of using uniformly spaced quantization values, NF4 uses values derived from the quantiles of a standard normal distribution. This allocates more representational resolution where weights are concentrated (near zero) and less in the sparse tails.

---

## 1. Why NF4 exists

A 4-bit representation provides:

\[
2^4=16
\]

possible bit patterns. Therefore, each weight must be represented using one of 16 available values.

The central design question is:

**Which 16 values should a 4-bit quantizer use to represent pretrained neural-network weights?**

Different quantization methods choose these values differently:

- **Uniform quantization:** Uses evenly spaced numerical levels.
- **FP4:** Uses levels determined by a small floating-point representation.
- **NF4:** Uses levels derived from the quantiles of a standard normal distribution.

The motivation for NF4 is that pretrained neural-network weights are often approximately distributed around zero, with many weights close to zero and fewer weights in the tails.

Uniformly spaced levels do not make the most efficient use of the 16 available values for this distribution.

NF4 places its quantization levels according to the expected distribution of the weights.

## 2. Minimal background: Quantiles and quantile quantization

### 2.1 Quantile

A quantile is a value below which a specified proportion of observations lies.

For example, the 90th percentile is the value below which approximately 90% of observations lie.

### 2.2 CDF and quantile function

The cumulative distribution function (CDF) maps a value to its cumulative probability:

\[
F(x)=P(X\leq x)
\]

The quantile function performs the inverse operation: it maps a probability to the corresponding value.

\[
Q(p)=F^{-1}(p)
\]

**Think of it this way:**

- **CDF:** Given a value, tell me what proportion of observations is below or equal to it.
- **Quantile function:** Given a proportion, tell me the corresponding value.

For actual observed data, quantiles can be estimated using the empirical cumulative distribution function (ECDF).

Exact empirical quantile estimation can be computationally expensive for large tensors. Approximate algorithms can be faster but may introduce errors in the estimated quantile boundaries.

### 2.3 Why the paper avoids repeatedly estimating empirical quantiles

If the underlying distribution is known, its theoretical quantiles can be calculated once and reused.

The QLoRA paper uses the observation that pretrained weights are often approximately zero-centred normal:

\[
W\sim\mathcal{N}(0,\sigma^2)
\]

Different tensors can have different standard deviations, but their distribution shapes remain the same after accounting for scale:

\[
Z=\frac{W}{\sigma}
\]

\[
Z\sim\mathcal{N}(0,1)
\]

Therefore, the quantile structure can be built using the theoretical standard normal distribution instead of estimating empirical quantiles separately for every tensor.

**Important:** Neural-network weights are only approximately normally distributed. NF4 is designed around this useful empirical approximation, not a guarantee that every weight tensor follows a perfect Gaussian distribution.

---

## 3. Constructing the NormalFloat codebook

### 3.1 What is a codebook?

A codebook is a fixed collection of representative values used to represent the original data.

With 4-bit quantization, we have 16 possible values:

\[
\mathcal{Q}_{NF4}=\{q_0,q_1,\ldots,q_{15}\}
\]

A weight is represented by the index of its selected codebook value rather than storing the original full-precision number.

Two concepts must be distinguished:

- **Quantile boundaries:** Divide the distribution into regions.
- **Quantization values:** Representative values used to reconstruct the original weights.

### 3.2 The paper's midpoint construction (Equation 4)

The QLoRA paper introduces the following equation:

\[
q_i=\frac{1}{2}\left[
Q_X\left(\frac{i}{2^k+1}\right)
+
Q_X\left(\frac{i+1}{2^k+1}\right)
\right]
\tag{4}
\]

Where:

- \(q_i\): The ith quantization value.
- \(k\): Number of bits.
- \(2^k\): Number of available quantization values.
- \(Q_X(p)\): Quantile function of the standard normal distribution \(\mathcal{N}(0,1)\).

**Why do we use \(2^k+1\)?**

For \(2^k\) quantization bins, we need \(2^k+1\) boundaries.

For example, four bins require five boundaries:

\[
0,\;0.25,\;0.50,\;0.75,\;1
\]

These boundaries divide the distribution into four equally populated regions.

The representative quantization value is calculated as the midpoint of two adjacent quantile boundaries:

\[
q_i=\frac{b_i+b_{i+1}}{2}
\]

This is the intuition behind Equation (4).

The midpoint is a representative value inside the corresponding interval. It is not necessarily the mean of the actual observations inside that interval.

**Important:** Equation (4) provides the midpoint construction. The final NF4 codebook requires an additional modification to ensure that zero is represented exactly.

### 3.3 Why does symmetric quantization have a zero-representation problem?

For a zero-centred normal distribution:

\[
Q_X(0.5)=0
\]

A symmetric construction with an even number of reconstruction values has an even number of slots around the centre.

Consequently, it does not naturally provide an exact reconstruction value of zero.

This is undesirable for neural networks because exact zero values can occur in:

- Padding positions.
- Masked or intentionally zero-valued entries.
- Pruned weights and sparse structures.

If the codebook has no zero value, an original zero must be represented by a nonzero value, introducing avoidable quantization error.

The authors solve this by constructing an asymmetric codebook that explicitly includes zero.

### 3.4 NF4's asymmetric construction: 7 negative + 1 zero + 8 positive

For 4-bit quantization:

\[
2^4=16
\]

The paper constructs two sets of quantile values:

**Negative side:**

\[
2^{4-1}=8
\]

**Positive side:**

\[
2^{4-1}+1=9
\]

Both sets include zero.

When the two sets are combined, one duplicate zero is removed:

\[
8+9-1=16
\]

Therefore, the final NF4 codebook contains:

\[
\boxed{7\text{ negative}+1\text{ zero}+8\text{ positive}=16}
\]

This gives us an exact representation of zero while still using all 16 available codes.

**Why is it asymmetric if the normal distribution is symmetric?**

The target distribution is still zero-centred and symmetric.

The asymmetry comes from the codebook construction, which reserves one of the 16 codes for exact zero. This leaves seven negative nonzero values and eight positive nonzero values.

### 3.5 Normalize the theoretical codebook into [-1, 1]

The theoretical normal quantile values are not naturally restricted to [-1,1].

The constructed quantization values are normalized so that the maximum absolute value becomes 1:

\[
q_i^{NF4}=
\frac{q_i}{\max_j|q_j|}
\]

The resulting codebook has:

\[
\min(\mathcal{Q}_{NF4})=-1
\]

\[
\max(\mathcal{Q}_{NF4})=1
\]

This gives us a fixed, reusable codebook.

### 3.6 Actual NF4 codebook values

The QLoRA paper provides the following values in Appendix H:

| 4-bit index | Binary code | NF4 value |
|---:|:---:|---:|
| 0 | `0000` | -1.000000 |
| 1 | `0001` | -0.696193 |
| 2 | `0010` | -0.525073 |
| 3 | `0011` | -0.394917 |
| 4 | `0100` | -0.284441 |
| 5 | `0101` | -0.184773 |
| 6 | `0110` | -0.091050 |
| 7 | `0111` | 0.000000 |
| 8 | `1000` | 0.079580 |
| 9 | `1001` | 0.160930 |
| 10 | `1010` | 0.246112 |
| 11 | `1011` | 0.337915 |
| 12 | `1100` | 0.440710 |
| 13 | `1101` | 0.562617 |
| 14 | `1110` | 0.722957 |
| 15 | `1111` | 1.000000 |

Important observations:

1. There are exactly 16 values.
2. Zero is represented exactly at index 7.
3. The quantization levels are not uniformly spaced.
4. There are seven negative nonzero values and eight positive nonzero values.
5. The values are more concentrated near zero than near the extremes.

**Interview intuition:** NF4 allocates more representational resolution to the dense central region of a normal distribution rather than wasting equally spaced levels across the entire numerical range.

---

## 4. How actual weights are quantized using NF4

Constructing the codebook is only one part of the process. We also need to map actual neural-network weights to the codebook values.

QLoRA uses block-wise quantization.

A tensor is divided into blocks, and each block gets its own scaling constant. The paper uses a block size of 64 for NF4 weights in its described setup.

For one block:

### Step 1: Calculate the absolute maximum

\[
c=\max_i|w_i|
\]

Here, \(c\) is the block's absolute maximum or absmax scaling constant.

### Step 2: Normalize the weights

\[
\widetilde{w}_i=\frac{w_i}{c}
\]

Because \(c\) is the maximum absolute value:

\[
\widetilde{w}_i\in[-1,1]
\]

### Step 3: Map each normalized weight to the nearest NF4 level

\[
j_i=
\arg\min_{j\in\{0,\ldots,15\}}
|\widetilde{w}_i-q_j^{NF4}|
\]

Here, \(j_i\) is the selected codebook index.

This index requires only 4 bits.

### Step 4: Store the 4-bit index and scaling information

Each quantized weight is represented by:

- Its 4-bit NF4 index.
- The block's scaling constant.

The original full-precision weight is not stored directly.

### Step 5: Dequantize when needed

The approximate reconstructed weight is:

\[
\widehat{w}_i=c\cdot q_{j_i}^{NF4}
\]

The result is an approximation of the original weight.

---

## 5. Complete numerical example: NF4 quantization end to end

Let's quantize a small block manually.

For readability, this example uses seven weights. Real implementations typically use larger blocks, such as 64 weights.

### Original block

\[
W=[-1.2,-0.5,-0.1,0,0.2,0.7,1.1]
\]

### Step 1: Find the absolute maximum

\[
c=\max(|-1.2|,|-0.5|,\ldots,|1.1|)
\]

\[
\boxed{c=1.2}
\]

### Step 2: Normalize every weight

Divide each weight by 1.2:

\[
\widetilde{W}=
[-1,-0.416667,-0.083333,0,0.166667,0.583333,0.916667]
\]

All normalized values now lie in [-1,1].

### Step 3: Find the nearest NF4 codebook value

For each normalized value, compare its distance to all 16 NF4 values and select the closest one.

| Original weight | Normalized weight | Nearest NF4 value | Index | 4-bit code |
|---:|---:|---:|---:|:---:|
| -1.2 | -1.000000 | -1.000000 | 0 | `0000` |
| -0.5 | -0.416667 | -0.394917 | 3 | `0011` |
| -0.1 | -0.083333 | -0.091050 | 6 | `0110` |
| 0.0 | 0.000000 | 0.000000 | 7 | `0111` |
| 0.2 | 0.166667 | 0.160930 | 9 | `1001` |
| 0.7 | 0.583333 | 0.562617 | 13 | `1101` |
| 1.1 | 0.916667 | 1.000000 | 15 | `1111` |

Let's examine one value.

Original weight:

\[
w=-0.5
\]

Normalize:

\[
\widetilde{w}=\frac{-0.5}{1.2}
=-0.416667
\]

Its closest NF4 value is:

\[
q_3=-0.394917
\]

Therefore, we store its index:

\[
3_{10}=0011_2
\]

We do not store -0.416667 itself.

### Step 4: Store the quantized representation

The block's 4-bit codes are:

```text
0000 0011 0110 0111 1001 1101 1111
```

The associated block scale is:

\[
c=1.2
\]

The 4-bit indices identify the codebook values, while the scale preserves the magnitude of the original block.

### Step 5: Dequantize the values

Multiply each selected codebook value by the original block scale:

\[
\widehat{w}_i=c\cdot q_{j_i}^{NF4}
\]

| Original weight | Selected NF4 value | Scale | Reconstructed weight |
|---:|---:|---:|---:|
| -1.2 | -1.000000 | 1.2 | -1.200000 |
| -0.5 | -0.394917 | 1.2 | -0.473901 |
| -0.1 | -0.091050 | 1.2 | -0.109260 |
| 0.0 | 0.000000 | 1.2 | 0.000000 |
| 0.2 | 0.160930 | 1.2 | 0.193116 |
| 0.7 | 0.562617 | 1.2 | 0.675140 |
| 1.1 | 1.000000 | 1.2 | 1.200000 |

### Step 6: Calculate quantization error

Absolute quantization error:

\[
E_i=|w_i-\widehat{w}_i|
\]

For the original weight -0.5:

\[
E=|-0.5-(-0.473901)|
\]

\[
E\approx0.026099
\]

For all seven weights:

| Original weight | Reconstructed weight | Absolute error |
|---:|---:|---:|
| -1.2 | -1.200000 | 0.000000 |
| -0.5 | -0.473901 | 0.026099 |
| -0.1 | -0.109260 | 0.009260 |
| 0.0 | 0.000000 | 0.000000 |
| 0.2 | 0.193116 | 0.006884 |
| 0.7 | 0.675140 | 0.024860 |
| 1.1 | 1.200000 | 0.100000 |

Notice that the original value 1.1 is reconstructed as 1.2 because its normalized value 0.916667 is closer to the NF4 level 1.0 than to 0.722957.

The exact zero is reconstructed with zero error because NF4 contains an exact zero codebook value.

**What this example demonstrates:**

NF4 quantization is not simply rounding a weight to the nearest 4-bit integer.

It involves:

1. Normalizing each block.
2. Selecting the nearest value from a non-uniform, distribution-aware codebook.
3. Storing the 4-bit index.
4. Using the block scale to reconstruct an approximation of the original weight.

---

## 6. Why NF4 is useful for normally distributed weights

### Uniform quantization

Uniform quantization distributes reconstruction levels at equal numerical distances.

It treats every region of the numerical range similarly, regardless of how frequently values occur there.

### NF4 quantization

NF4 distributes its reconstruction levels according to normal-distribution quantiles.

Since normal distributions have more probability mass near zero, NF4 allocates more resolution to the central region.

This makes its codebook better matched to the expected distribution of pretrained weights.

**Important:** NF4 is not a learned codebook that changes during fine-tuning. It is a fixed data type. The block scaling constants depend on the weight blocks, but the NF4 codebook values remain fixed.

---

## 7. Common misunderstandings to avoid

### 7.1 Does NF4 use equally spaced values?

No.

Its values are derived from normal-distribution quantiles and are non-uniformly spaced.

### 7.2 Does NF4 estimate quantiles from every weight tensor?

Not to construct its fixed codebook.

It uses theoretical quantiles from the standard normal distribution. Actual weights are normalized block-wise before being mapped to the codebook.

### 7.3 Why is the codebook asymmetric if the normal distribution is symmetric?

The distribution is still zero-centred and symmetric.

The codebook allocation is asymmetric because the construction explicitly reserves one of the 16 codes for exact zero, leaving seven negative nonzero values and eight positive nonzero values.

### 7.4 Does NF4 store the original weights in 4-bit floating-point format?

No.

It stores 4-bit indices into a fixed codebook, along with scaling metadata.

The codebook value multiplied by the block scale approximates the original weight.

### 7.5 Does normalization make all weight blocks follow exactly the standard normal distribution?

No.

Dividing by the block's absolute maximum ensures the values fit within [-1,1].

It does not make an arbitrary block exactly normally distributed or guarantee that its empirical quantiles match the theoretical normal quantiles.

### 7.6 Is NF4 always more accurate than FP4 or INT4?

Not for every possible tensor and every distortion metric.

Its design is particularly suited to approximately zero-centred normally distributed weights. If the actual distribution differs significantly, its advantage may be reduced.

### 7.7 Is NF4 the computation data type in QLoRA?

No.

In the QLoRA setup:

- NF4 is the low-precision **storage representation** of the frozen base-model weights.
- Quantized weights are dequantized to a computation type, commonly BF16, when used for matrix operations.
- LoRA adapter weights are trainable and typically use BF16 in the described setup.

---

## 8. Interview-ready explanation

**Question: What is NF4, and why does QLoRA use it?**

NF4, or 4-bit NormalFloat, is a non-uniform 4-bit quantization data type designed for approximately zero-centred normally distributed neural-network weights.

A 4-bit representation provides 16 possible codes. Instead of using uniformly spaced values, NF4 constructs a fixed codebook using quantiles of the standard normal distribution. This allocates more representational resolution near zero, where pretrained weights are typically concentrated.

The codebook is constructed asymmetrically to include an exact zero while still using all 16 codes. It contains seven negative values, one zero, and eight positive values.

During quantization, the weight tensor is divided into blocks. Each block is normalized by its absolute maximum so that its values fit within [-1,1]. Each normalized weight is mapped to the nearest NF4 codebook value, and its 4-bit index is stored along with the block's scaling information.

During computation, the selected codebook value is multiplied by the block scale to reconstruct an approximation of the original weight.

NF4 is useful because its codebook is matched to the approximate distribution of pretrained weights, providing better quantization performance than the FP4 and INT4 alternatives evaluated in the QLoRA paper.

---

## 9. Quick revision sheet

| Question | Key answer |
|---|---|
| Why NF4? | Designed for approximately zero-centred normal weights |
| Number of codes? | \(2^4=16\) |
| Codebook source? | Quantiles of \(\mathcal{N}(0,1)\) |
| Why non-uniform? | Normal weights concentrate near zero |
| Why asymmetric? | To include exact zero while using all 16 codes |
| Negative / zero / positive? | 7 / 1 / 8 |
| Codebook range? | [-1,1] |
| Weight normalization? | Divide by block absolute maximum |
| Quantization? | Map to nearest NF4 codebook value |
| Stored representation? | 4-bit codebook index plus scaling metadata |
| Dequantization? | Codebook value multiplied by block scale |
| Does the codebook learn during training? | No, it is fixed |
| Typical QLoRA block size? | 64 for the NF4 weights in the paper's setup |
| Computation type? | Commonly BF16, not NF4 |

---

## 10. Source

- Dettmers et al., **QLoRA: Efficient Finetuning of Quantized LLMs**, NeurIPS 2023.
- Section: 4-bit NormalFloat Quantization.
- Appendix H: NormalFloat 4-bit Data Type (contains the exact NF4 values and construction visualization).
- [Original QLoRA paper (PDF)](https://proceedings.neurips.cc/paper_files/paper/2023/file/1feb87871436031bdc0f2beaa62a049b-Paper-Conference.pdf)

---

## Final mental model

**NF4 codebook construction:**

\[
\boxed{
\text{Normal distribution}
\rightarrow
\text{Theoretical quantiles}
\rightarrow
\text{NF4 codebook}
}
\]

**Quantization of actual weights:**

\[
\boxed{
\text{Weight block}
\rightarrow
\text{Absmax normalization}
\rightarrow
\text{Nearest NF4 code}
\rightarrow
\text{4-bit storage}
}
\]

**Dequantization:**

\[
\boxed{
\text{4-bit code}
\rightarrow
\text{NF4 codebook value}
\rightarrow
\text{Multiply by block scale}
\rightarrow
\text{Approximate weight}
}
\]