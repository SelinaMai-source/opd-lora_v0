# V4 training diagnostics

Set `opsd.log_diagnostics` to the YAML boolean `true` in a diagnostic
run of R+OPSD, SDDR+vanilla OPSD or a selected gated variant. It defaults
to `false`. Use the same stream, seed and budget for each method and keep
these runs separate from the primary accuracy and timing comparison.

## Interpreting train_metrics.json

Each task resets all statistics. The following keys are top-level entries.
All means with no observations are JSON null.

| Key | Observation unit | Quantity |
| --- | --- | --- |
| `diag.grad_cos_mean` | Joint minibatch with two nonzero gradient norms | Cosine of the CE and weighted OPSD gradients |
| `diag.grad_cos_neg_frac` | Same minibatches | Fraction with strictly negative cosine |
| `diag.ce_gnorm_mean` | Joint minibatch | L2 norm of the CE gradient |
| `diag.opsd_gnorm_mean` | Joint minibatch | L2 norm of the gradient of λ times OPSD |
| `diag.opsd_current_mean` | Active current presentation | Mean token JSD |
| `diag.opsd_compatible_replay_mean` | Active compatible replay presentation | Mean token JSD |
| `diag.opsd_incompatible_replay_mean` | Active incompatible replay presentation | Mean token JSD |

`diagnostics.gradient_probes` stores the batch index, both norms and cosine
before clipping or optimization. CE covers the full supervised minibatch.
OPSD averages the presentations that reach teacher scoring. The cosine
measures the alignment of these two **batch** objectives. A mixed minibatch
still contributes exactly one gradient measurement. CE-only minibatches
have no probe. A zero norm leaves the cosine null and contributes to the
corresponding norm average.

Each of the three entries in `diagnostics.by_source` records `n_presented`,
`n_effective` and an array of `samples`. Each sample contains zero-based
batch and presentation indices, rollout token count, the unweighted JSD
used in training and teacher and student entropies. All three quantities
are means in nats over the same scored rollout positions. Each active
presentation receives equal weight in its source mean, including repeated
presentations. For a pooled estimate, concatenate the per-sample or
per-batch arrays across tasks before computing statistics.

Scope, length and rollout quality gates can remove a whole source. Empty
groups have no samples. Their missing JSD and entropy provide no evidence
about what a teacher would have predicted on excluded rows. Use the two
ungated runs for the comparison of compatible and incompatible replay.
The gated run describes the subset that survives selection.

## Gradient and memory accounting

On joint minibatches, backpropagate CE and transfer ownership of its
LoRA gradient buffers to a temporary list. Clear the parameter gradient
slots and backpropagate λ times OPSD. Accumulate float32 squared norms and
dot products one parameter at a time. Missing coordinates contribute zero.
Restore the sum of both gradients, plus any gradients present at entry,
and apply the usual optimizer step once. This uses the same forward graphs
and sampled tokens as training. Each graph is traversed once. No additional
rollout, teacher call, gradient probe backward or graph retention is needed.

Diagnostics add a temporary set of LoRA gradients, reductions and chunked
entropy computation. Floating-point accumulation order may differ from a
single joint backward. The CPU tests compare both gradients and optimizer
updates, including checkpointed dropout, and verify that the RNG state
matches. The actual runtime and peak memory overhead require GPU measurements.
