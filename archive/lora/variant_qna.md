What limitation of the original LoRA does it address?



What fundamental change does it introduce?



How does it work mathematically or architecturally?



What are its advantages and limitations?



When would you choose it over standard LoRA?



Variant	What you should understand	Priority
LoRA	Low-rank decomposition, initialization, rank, alpha, merging, limitations	Essential
QLoRA	4-bit quantization, NF4, double quantization, paged optimizers, memory savings	Very high
rsLoRA	Why \(\alpha/\sqrt r\), rank scaling and learning stability	Medium
DoRA	Weight decomposition into magnitude and direction; how it differs from LoRA	Medium
AdaLoRA	Adaptive rank allocation based on importance	Medium
LoRA+	Different learning rates for A and B	Medium-low
VeRA	Shared frozen random matrices and trainable scaling vectors	Low
OFT / BOFT	Orthogonal transformations for adaptation	Low