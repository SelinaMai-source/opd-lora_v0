# First-stage reproducibility audit

The repeated runs used the frozen reference commits and one task. The paired groups agreed on the initial adapter, RNG states around replay selection, and the first-task training order. Every group used zero historical presentations before the first update.

- instrdialog ce: 6 runs, 1 distinct first updates and 6 distinct final adapters. Token F1 ranged from 0.105594 to 0.146965.
- instrdialog opsd: 6 runs, 5 distinct first updates and 6 distinct final adapters. Token F1 ranged from 0.089347 to 0.149186.
- instrdialogpp ce: 6 runs, 1 distinct first updates and 6 distinct final adapters. Token F1 ranged from 0.866667 to 0.866667.
- instrdialogpp opsd: 6 runs, 1 distinct first updates and 6 distinct final adapters. Token F1 ranged from 0.866667 to 0.866667.

The forward-only teacher had no gradient, CE omitted rollouts and OPSD produced student trajectories and nonzero finite updates. The trace measures the earliest observed divergence. It does not identify a particular nondeterministic CUDA kernel.
