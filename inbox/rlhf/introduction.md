The basic pipeline for RLHF involves three steps
1. a language model that can follow
user questions must be trained 
2. human preference data must be
collected for the training of a reward model of human preferences
3. the language model can be optimized with an RL optimizer of choice, by sampling generations
and rating them with respect to the reward model

 Post-training can be summarized as a many-stage training process
using three optimization methods:
1. Instruction / Supervised Fine-tuning (IFT/SFT), where we teach formatting and form
the base of instruction-following abilities. This is largely about learning features in language.
2. Preference Fine-tuning (PreFT), where we align to human preferences via RLHF and
related methods (and get a smaller bump in capabilities at the same time). This is
largely about style of language and subtle human preferences that are hard to quantify.
3. Reinforcement Learning with Verifiable Rewards (RLVR), the newest type of post￾training that boosts performance on verifiable domains with more RL training.

The most compelling view of how RLHF works is to consider how style applies to interactions
you have with language models. The style, closely related to tone or format, of information
presented is crucial to how it is learned. Style is often used to describe the manner of the
model.

Instruction fine-tuning would provide the basic ability for models to respond reliably in the
question-answering format, and RLHF is what takes these answers and crafts them into the
reliable, warm, and engaging answers we now expect from language models

```
Intuitively, this can be seen in how the optimization techniques are applied. 
 - Instruction fine-tuning trains the model to predict the next token when the text preceding is close to
examples it has seen. 
 - It is optimizing the model to more regularly output specific features in text. **This is a per-token update.**
```

```
RLHF on the other hand tunes completions on the response level rather than looking at the
next token specifically. Additionally, it is telling the model what a better response looks like,
rather than a specific response it should learn.
 RLHF also shows a model which types of
responses it should avoid, i.e. negative feedback.
```

