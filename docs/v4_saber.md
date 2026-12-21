# SABER in the v4 CITB comparison

Report this entry as **SABER (LoRA adaptation, oracle task ID)**. At evaluation
the source task ID selects the adapter. The method stores one rank-16 adapter
and a CPU gradient basis per task. These advantages and the extra updates
make this an auxiliary comparison outside the single-adapter results.

With `v31.version: v4`, [the adapter](../baselines/saber/method.py) follows
the full-gradient projection in the [author implementation](https://github.com/OptMN-Lab/SABER-ICML-2026/blob/bb194544d66f28223f05c7bbe40ab19ea9aa28bf/saber/core.py).
For each task we collect up to four minibatch gradients after ordinary CE
training. Every column of G contains all trainable LoRA coordinates in a
stable parameter-name order. We retain the nonzero left singular directions
Q of G and remove Q(Qᵀg) from each refinement gradient g. A mismatch between
the basis and the number of adapter coordinates stops the run. Earlier
protocols retain the legacy weight-based projection, which could zero the
tail of the flattened gradient.

The original implementation operates on prompts and can grow the protected
space after refinement. This adaptation uses a fixed basis of at most four
directions per LoRA adapter. It retains the v3 similarity heuristic,
selecting older adapters whose normalized mean gradient has positive cosine
similarity of at least 0.1 with the current task's mean gradient. The author
implementation also probes each old prompt on the new task. The v4 heuristic
avoids those additional per-task probes.

The matched CE schedule covers 45 current examples on the first task and
56 current presentations thereafter, including 11 repeats. Gradient
capture and eight manual refinement steps per selected adapter are extra.
The training log gives their actual counts in `saber_capture_batches`,
`saber_capture_examples`, `saber_refine_updates` and
`saber_refine_examples`. No additional model download is required.
[CPU tests](../tests/test_v4_saber.py) check projections across tensors,
zero rank, dimension mismatch, update accounting and v3 routing through
the legacy implementation.
