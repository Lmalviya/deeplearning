# Deep Dive: The Three Reasons Cosine Similarity Can Mislead You

This note slows down and teaches each of the three failure modes on its own, one at a time, with the mechanism spelled out and a worked example you can verify by hand. Read them in order — Issue 1 and Issue 2 are genuinely different root causes, and Issue 3 is a *consequence* of both.

---

# Issue 1: Gauge Freedom — When the Embeddings Themselves Aren't Unique

## 1.1 Start with the setup: what is the model actually trying to do?

Imagine a recommendation system (think: Netflix). You have a big table of users and movies, and (for the ratings you've observed) a rating in each cell. The model's job is **matrix factorization**: represent every user as a short vector, every movie as a short vector, such that

$$\text{predicted rating}(\text{user}, \text{movie}) = \mathbf{u}_{\text{user}} \cdot \mathbf{v}_{\text{movie}}$$

The training process adjusts these vectors so that the dot product of a user's vector and a movie's vector approximates the actual rating. Over many users and movies, a pattern emerges: one dimension of the vector might come to represent "how much this user likes action movies," another "how much this user likes romance," and so on — the model has no explicit labels for this, it just discovers whatever dimensions are most useful for predicting ratings accurately.

**The important detail:** the training objective (get closer to the correct rating) only ever looks at the **dot product** $\mathbf{u} \cdot \mathbf{v}$. It never directly looks at $\mathbf{u}$ or $\mathbf{v}$ individually, and it never looks at their angle.

## 1.2 The problem: many different embeddings give the exact same predictions

Here's the key insight. Suppose you have a solution — some set of user vectors and movie vectors that predicts ratings well. Now take **any** dimension of your embedding space, and:

- **stretch** every user's value on that dimension by some number $d$,
- **shrink** every movie's value on that same dimension by $\frac{1}{d}$.

What happens to the predicted rating? Let's check with one dimension in isolation: the contribution to the dot product from that dimension was $u_i \cdot v_i$. After the rescaling, it becomes $(u_i \cdot d) \cdot (v_i / d) = u_i \cdot v_i$ — **exactly unchanged.** You can do this independently, with a different scaling factor $d$, for *every* dimension, and the model's predictions (and therefore its training loss — how "correct" it is) don't change at all. Mathematically, this rescaling is represented by a diagonal matrix $D$ (one scaling factor per dimension): the transformation $\mathbf{u} \to \mathbf{u}D$, $\mathbf{v} \to \mathbf{v}D^{-1}$ leaves every dot product, and therefore every predicted rating, identical.

This means: **there isn't one correct set of embeddings. There's an entire family of equally-correct embeddings**, related to each other by these rescalings. Which particular member of that family the optimizer happens to land on is essentially an accident of initialization, random seed, and optimization path — it's arbitrary.

## 1.3 Worked example: watch cosine similarity move while the model's "opinion" stays fixed

Let's make this concrete with two 2-dimensional embeddings.

**Original embeddings** (Solution A):
$$\mathbf{a} = [2, 1], \qquad \mathbf{b} = [3, 0.5]$$

Dot product: $\mathbf{a}\cdot\mathbf{b} = (2)(3) + (1)(0.5) = 6 + 0.5 = 6.5$

Norms: $\Vert\mathbf{a}\Vert_2 = \sqrt{4+1} = 2.236$, $\Vert\mathbf{b}\Vert_2 = \sqrt{9+0.25} = 3.041$

Cosine similarity: $\dfrac{6.5}{2.236 \times 3.041} = \dfrac{6.5}{6.80} \approx \mathbf{0.956}$

**Now apply a gauge transformation.** Pick $D = \text{diag}(2, 0.5)$ — stretch dimension 1 by 2×, shrink dimension 2 by 0.5×, and apply the *inverse* to $\mathbf{b}$:

$$\mathbf{a}' = [2 \times 2,\ 1 \times 0.5] = [4, 0.5]$$
$$\mathbf{b}' = [3 \div 2,\ 0.5 \div 0.5] = [1.5, 1]$$

Dot product: $\mathbf{a}'\cdot\mathbf{b}' = (4)(1.5) + (0.5)(1) = 6 + 0.5 = 6.5$ — **identical to before.** If this were a recommender system, it would predict the *exact same rating* for this user/movie pair. Nothing about the model's real-world behavior changed.

But now check the norms: $\Vert\mathbf{a}'\Vert_2 = \sqrt{16+0.25} = 4.031$, $\Vert\mathbf{b}'\Vert_2 = \sqrt{2.25+1} = 1.803$

Cosine similarity: $\dfrac{6.5}{4.031 \times 1.803} = \dfrac{6.5}{7.27} \approx \mathbf{0.894}$

**The cosine similarity dropped from 0.956 to 0.894 — a meaningful-looking change — even though the underlying model is functionally identical and would make identical predictions in both cases.** If you were using cosine similarity to decide "how similar is this user's taste to this movie," you'd get a different answer depending on which arbitrary, equally-valid version of the model you happened to end up with. That's what "arbitrary and therefore meaningless" refers to.

## 1.4 Why does this happen to cosine but not to the dot product?

This is the mechanical heart of the issue, and it's worth sitting with:

- The **dot product** sums up *paired* terms: $u_i \times v_i$ for each dimension. When you scale $u_i$ by $d$ and $v_i$ by $1/d$, those two scalings sit in the *same term* and cancel each other out perfectly, every time.
- A **norm**, however, only ever looks at *one* vector at a time: $\Vert\mathbf{u}\Vert_2^2 = \sum u_i^2$. When you scale $u_i$ by $d$, there is no partner $1/d$ anywhere in that calculation to cancel it — the norm just gets bigger or smaller. Since cosine similarity is (dot product) ÷ (norm × norm), the numerator stays put while the denominator moves — so the ratio changes.

**In one sentence:** dot product is immune because the scaling and its inverse always appear glued together in the same term; norms are vulnerable because they never see that inverse partner.

## 1.5 What this means practically

This specific failure mode applies most directly to embeddings from models where **only the dot product (or a similar bilinear form) was ever part of the training objective** — classic matrix-factorization recommenders being the textbook case. If nothing during training ever forced the vectors onto a fixed length or fixed geometry, there's nothing stopping the optimizer from landing on any member of that whole family of equally-valid rescaled solutions — and cosine similarity computed afterward is riding on that arbitrary choice.

**The fix isn't "never use cosine similarity."** It's:
- If the model wasn't trained with a normalization constraint, prefer the **dot product** over cosine similarity for that model's embeddings — dot product is invariant to exactly this kind of ambiguity.
- Or, better: if you want cosine similarity to be trustworthy, **build the constraint into training itself** — force embeddings onto the unit sphere (or optimize cosine similarity directly, as most modern sentence-embedding models do) so this rescaling freedom can't exist in the first place. Once that constraint exists, the ambiguity in Section 1.2 disappears entirely, because there's no longer any "slack" left in the solution for an optimizer to arbitrarily exploit.

---

# Issue 2: Anisotropy — When Every Vector Points Roughly the Same Way

## 2.1 An analogy first

Imagine a packed stadium crowd, and everyone in it is facing roughly the same corner of the field — maybe there's a big screen there. If you now ask, "Find me two people facing the same direction," the answer is: almost anyone, compared to almost anyone else. Facing direction stops being useful information for telling people apart, because *everyone* shares it.

This is exactly what happens inside many neural embedding models. Instead of the model's vectors spreading out to use the full space evenly (which would make "same direction" a meaningful, rare signal), they collapse into a **narrow cone** — a small region where most vectors point roughly the same way. This phenomenon has a name: **anisotropy** ("not the same in every direction").

## 2.2 Why this wrecks cosine similarity specifically

Cosine similarity's entire value proposition is: "if the angle between two vectors is small, they're pointing the same way, which should mean something." But if *every* vector in your space is squeezed into a narrow cone, then *every pair* of vectors has a small angle between them — related or not. The background "floor" of cosine similarity between two totally unrelated pieces of text stops being near 0 (as you'd naively expect) and instead sits somewhere much higher, sometimes 0.7–0.9+.

Researchers have run exactly this experiment: take many *random, unrelated* pairs of text and check their average cosine similarity. In a well-behaved ("isotropic") space, that average should sit near zero. In practice, across models like BERT, ELMo, and GPT-2, it doesn't — confirming the vectors really are clustering into a shared direction rather than spreading out.

**Concrete symptom to recognize:** if you compare two clearly unrelated sentences — say, one about a hospital discharge and one about a quarterly earnings report — and they still score a high cosine similarity, that's not a bug in your comparison, it's the anisotropy effect making itself known.

## 2.3 Where does this shared direction come from? (the mechanism)

It's not one single cause — researchers have found several contributing mechanisms, and it's worth understanding at least two of them so this doesn't feel like a mysterious black box:

**(a) Word/token frequency bias.** Very common words end up positioned differently than rare words purely because of how models learn to predict them, not because of their meaning. This creates a component of every embedding that reflects "how common was this token" rather than "what does this mean" — and since most tokens (and the sentences built from them) share this component to some degree, it becomes a shared direction baked into everything.

**(b) Self-attention amplifying a shared bias.** In transformer architectures specifically, research has shown that the self-attention mechanism itself can amplify any shared component that queries and keys have in common — this is a structural property of the attention math, not just a side-effect of the training data. Even artificially constructed transformer blocks (with no real training at all) will drift toward this narrow-cone behavior, showing the effect is partly built into the architecture, not purely learned from biased data.

## 2.4 Seeing the math of why this fools cosine similarity

Here's a simplified way to see the mechanism algebraically. Suppose every embedding $\mathbf{x}$ in your space can be thought of as:

$$\mathbf{x} = \mathbf{m} + \mathbf{x}'$$

where $\mathbf{m}$ is a large **shared background direction** (common to nearly everything in the space) and $\mathbf{x}'$ is a small **residual** that actually captures what makes this particular item distinct.

Now take the dot product of two such vectors, $\mathbf{u} = \mathbf{m}+\mathbf{u}'$ and $\mathbf{v} = \mathbf{m}+\mathbf{v}'$:

$$\mathbf{u}\cdot\mathbf{v} = \Vert\mathbf{m}\Vert_2^2 + \mathbf{m}\cdot\mathbf{u}' + \mathbf{m}\cdot\mathbf{v}' + \mathbf{u}'\cdot\mathbf{v}'$$

If $\mathbf{m}$ is large relative to the residuals (which is exactly what "narrow cone" / anisotropy means), the term $\Vert\mathbf{m}\Vert_2^2$ dominates the whole sum — **regardless of whether $\mathbf{u}'$ and $\mathbf{v}'$ (the parts that actually encode meaning) are related or not.** The genuinely meaningful term, $\mathbf{u}'\cdot\mathbf{v}'$, gets drowned out by the shared background noise. This is precisely why two unrelated sentences can still score a high similarity: most of that score is coming from both of them sharing the same background direction $\mathbf{m}$, not from any real semantic overlap.

## 2.5 How to detect and fix it

**Detecting it:** compute the average cosine similarity across a large sample of *random, unrelated* pairs from your embedding set. If that average sits noticeably above 0 (especially if it's above ~0.3–0.5), your space is anisotropic, and your similarity scores for "related" pairs are being compressed into a much smaller usable range than you think.

**Fixing it, roughly in order of effort:**
- **Mean-centering:** subtract the average embedding (across your whole dataset) from every individual embedding before comparing. This directly removes the shared background direction $\mathbf{m}$ from the equation, since after subtraction there's no common $\mathbf{m}$ left for the dot product to latch onto.
- **Whitening:** a stronger version of mean-centering that also rescales each dimension so that the *spread* (variance) is equal across all directions — removing the narrow-cone shape entirely, not just its center.
- **Better training objectives:** contrastive/triplet-style training explicitly pushes unrelated things apart and related things together during training itself, which tends to produce naturally more isotropic embeddings without needing any after-the-fact correction.

---

# Issue 3: Cosine Scores Aren't a Universal Ruler

## 3.1 The core problem, in one line

A cosine similarity of 0.8 does not mean the same thing in every model. "High" and "low" are only meaningful *relative to that specific model's own typical range of scores* — and Issue 2 (anisotropy) is exactly what shifts that range around from model to model.

## 3.2 Why this follows directly from Issue 2

If Model A is heavily anisotropic, its "floor" for unrelated pairs might already sit at 0.6 — meaning a 0.8 score for a specific pair is barely above the noise floor, not a strong match. If Model B is closer to isotropic, its floor for unrelated pairs might sit near 0.05 — meaning a 0.8 score there is a genuinely strong signal. **The identical number, 0.8, means something completely different in each case**, purely because of the underlying geometry of each model's embedding space, which has nothing to do with your actual data.

## 3.3 The analogy that makes this stick

Think of it like reading "72°" off two different thermometers without knowing which scale they use. 72°F is a mild, comfortable day. 72°C would mean something is on fire. The number alone tells you nothing until you know the scale it was measured on. Cosine similarity scores work the same way: the number is meaningless in isolation — you need to know your specific model's typical score distribution to interpret it.

## 3.4 The practical consequence

- **Never hardcode a similarity threshold** (like "treat anything above 0.75 as a match") without first checking what that model's typical scores look like for known-related and known-unrelated pairs in *your* data.
- **Never assume a threshold transfers** if you swap embedding models — recalibrate it from scratch.
- The one reliable move: build a small labeled set of pairs you already know are related/unrelated, run them through your actual model, and look at where the scores land *for that model* before deciding on any cutoff.

---

## How the Three Issues Connect

These aren't three unrelated trivia facts — they come from two distinct root causes, with the third being a symptom of both:

| Issue | Root cause | What it breaks |
|---|---|---|
| 1. Gauge freedom | The training objective never constrained the embeddings' scale/orientation, so many equally-valid solutions exist | Cosine similarity becomes arbitrary — it depends on *which* equally-valid solution the optimizer happened to land on |
| 2. Anisotropy | The model's geometry collapses into a shared, dominant direction (from data bias, architecture, or both) | Cosine similarity's "floor" for unrelated items rises, compressing the useful signal into a small range |
| 3. Non-portable scores | A direct consequence of #2 varying model-to-model | Raw cosine numbers can't be compared or thresholded across different models without recalibration |

The single thread running through all three: **cosine similarity is only as trustworthy as the geometry it's measuring.** It never manufactures meaning on its own — it reports whatever structure the embedding space actually has, for better or worse.