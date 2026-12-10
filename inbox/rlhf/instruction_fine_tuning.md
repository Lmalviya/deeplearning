Instruction Fine-Tuning

Early large pretrained language models were trained with a next-token prediction objective
and, by default, did not come with an explicit interface for following instructions.

A practical next step was instruction fine-tuning, which teaches the model to respond in an instruction￾response format rather than just continuing text.

For example, given the prompt “What is
the capital of France?”, a base model might continue with “What is the capital of Germany?
What is the capital of Italy?. . . ” — simply extending the pattern of questions — while an
instruction-tuned model would respond with “The capital of France is Paris.”

Since its discovery, instruction fine-tuning, also called colloquially just instruction tuning,
has matured and is standard practice across many language modeling pipelines. At its core,
IFT is the simplest method for adapting language models to a desired task distribution.
It serves as the foundation for RLHF by preparing the model for a format of instructions
that is known as question-answering, and it is the first tool used by those attempting to
apply modern techniques to new domains. Without a basic level of instruction-following
abilities, most of the pipelines we discuss in this book—from preference data collection to
online RLHF optimization—cannot be performed


While the loss function is the same as that used in pretraining, there are a few key imple￾mentation details that differ from the setting used for pretraining
Smaller batch sizes: Compared to pretraining, instruction tuning (and other post￾training techniques such as preference fine-tuning) use substantially smaller batch
sizes to optimize well on a narrower data distribution while preserving the model’s generalization from pretraining.

Prompt masking: When pretraining, every token in the batch is predicted autore￾gressively and the loss is then applied to them. For instruction tuning, the prompt
tokens are masked out so the model isn’t learning to accurately predict user queries –
just responses
1. Multi-turn masking: For multi-turn conversations, there are two common masking
choices. 
Multi-turn masking: For multi-turn conversations, there are two common masking
choices. 
2. Mask user turns only: all user turns are masked,
but every assistant turn is included in the loss.

Same loss function as pretraining: Instruction tuning uses the same autoregressive
loss function used in pretraining language models, but with substantially different data
and masking
Learning rate: SFT typically uses a learning rate one to two orders of magnitude
smaller than pretraining to best manage the different optimization dynamics (smaller
datasets, smaller batches, and a strong pretrained initialization all favor more con￾servative updates). For example, OLMo 2 uses a peak learning rate of 3 × 10−4
for
pretraining but 1 × 10−5
for SFT.
 Larger batches produce lower-variance gradient
estimates, which in turn supports a higher learning rate without destabilizing training –
a relationship known as the linear scaling rule.

