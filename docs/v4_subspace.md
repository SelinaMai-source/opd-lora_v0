# Subspace baselines for the v4 Fixed56 comparison

Both entries are LoRA adaptations. The experiment compares them on a shared
frozen backbone with the same query/value targets, adapter rank, optimizer,
CITB examples and evaluator as the other v4 runs. Their scores describe this
protocol. They cannot reproduce the authors' published numbers on other
datasets or with other trainable parameters.

The external-method wrapper supplies 45 fit examples at the first stage and
56 current presentations thereafter, including 11 repeats. No evaluation or
monitoring rows enter calibration. Neither method uses replay or modifies
backbone weights. Both require a fresh start if interrupted mid-run.

## SLoRA-Pre adaptation (`slora`)

[Paper, Algorithm 1](https://aclanthology.org/2026.acl-long.247/) and
[author implementation](https://github.com/alina1031/SLoRA/blob/0faf15fd6562ed3e146e8733205f59ef9742ba0f/src/train/cl_train_slora.py).

The method denoises after each task. Let the current and previous adapter
operators be BA and B₀A₀. Their difference is the stage update. The QR
factorization of the stacked factors gives a small core for randomized
range search without materializing the full operator. Candidate ranks are
the distinct values obtained from 10% through 100% of the adapter rank in
10% increments, rounded down with a minimum of one. The criterion is the
mean squared projection of the retained left singular vectors into the
frozen rank-r reference subspace, ‖U_cᵀ U_ref,r‖²_F / c. We account for the v3 wrapper's output signs. The
common input signs and scalar scaling do not affect the left subspace.

The original training script adds fresh adapters over a succession of merged
weights. Our adaptation keeps a single adapter, adds the selected increment
to the previous operator and truncates the result to the common rank. Its
frozen reference basis is approximated once using randomized subspace
iteration with four power steps. The normalized criterion uses a fixed
reference and only retained directions. The author code compares rank-r
spaces by including null vectors of the low-rank candidate. Our variant
omits those arbitrary directions and averages by candidate rank. Adam moments are cleared when the factor basis changes.
The per-module choices and mean selected rank are saved in training metrics.

## PaRSP-LoRA adaptation (`parsp`)

[Paper](https://aclanthology.org/2026.acl-long.1244/) and
[author implementation](https://github.com/JinhuiBot/PaRSP/tree/50f7155fbbeb4f5d67bca461d2175cec21f82009/parsp/methods).

The original method localizes backbone neurons with log-probability gain.
The adaptation works on LoRA factors. During the first supervised minibatch
of each stage, it estimates that gain to first order using the negative
activation times the loss gradient in each projection output channel.
The B-factor column gradient norms rank the corresponding A-factor rows,
including at zero initialization of B. If checkpointing suppresses the
activation hook, the B-factor row gradient norms provide an approximation.
Masks remain fixed within a stage. The default keeps half the attention
layers and 34% of rows in each selected factor, targeting about 17% active
rows after rounding. Sparsity is measured in factor coordinates, so it
does not imply equal sparsity in the composed weight matrix.

During the ordinary forward passes, each factor's inputs are mean pooled
over non-padding tokens per presentation. At stage end we update a
rank-64 sketch of the past uncentered second moment, retaining no text.
The protected directions have eigenvalues above 1e-6 times the largest
eigenvalue, reserving at least 30% of the input dimensions for adaptation
up to integer rounding. The row mask and projection apply to each AdamW
step, including weight decay, using only earlier stages' statistics.
There is no extra calibration pass and no external MMLU anchor. Thus
first-stage updates are masked but have no history constraint.

Optional `parsp` settings are `layer_ratio`, `row_ratio`, `rcond`,
`min_ratio` and `sketch_rank`. The emitted diagnostics include active
row count, total row count and number of history-projected factor matrices.
