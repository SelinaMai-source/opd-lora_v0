# controlled_v6 extension preregistration

## Scope and lineage

Start from v6 at `15d69cb3b178a5d1a51f5643704ff5b52fceb308`. The frozen historical Order B runs were trained at `7c0229d0381f64eb88ba5cae0d4c78c5ec2b7212`. Reuse all 15 v6 runs as historical records. In the factorial table only the six historical C and D cells enter. No v7 result substitutes for any training cell. Use the three archived v7 Joint trajectories only in the descriptive concentration analysis and keep their different protocol explicit.

Train the [51 registered cells](../../configs/v6_final/experiment_matrix.csv) in row order, one worker at a time. Every cell cold-starts the base model and LoRA. The [portable configurations](../../configs/v6_final/registered_configs.json) have per-cell hashes. The [order manifest](../../configs/v6_final/order_manifest.json) fixes stream-specific permutations of the existing InstrDialog++ split. Seed 2027 restores B, 2028 defines C and 2029 defines D. The order names refer to permutations, independent of the method codes C and D. B has previous results and is used for confirmation and component analysis. C and D are the two new orders. No selection based on test scores.

## Common protocol

The [protocol lock](../../configs/v6_final/protocol_lock.json) retains 38 tasks, training seeds 456, 42 and 789, 45 fit and five training monitor rows per task, monitor seed 456, ten fit memory examples per task, eleven replay slots after the first task and the original task identities. Use the v6 categorical and example RNG sequence and preserve all shared seed keys. Auxiliary sampling, reference and dropout keys are independent of method. Each run uses 2,117 presentations, 407 replays, 1,059 updates and 1,890 final predictions. A single ten-row memory requires one repetition in the first replay stage. Diagonal plus final evaluation gives 75 task assessments per run.

Use BF16, batch two, one pass per stage, LoRA rank 16 on q_proj and v_proj with alpha 32 and dropout 0.05, AdamW at 0.0002 with weight decay 0.01, no clipping and the inherited tokenizer, template and evaluation settings per model. The locked Qwen2.5-7B-Instruct model uses its own assistant boundary. All comparisons keep the monitor pass, including U3.

| Method | Initial source weights | Cap | Supervision |
|---|---|---|---|
| C | SDDR 0.1 | none | CE |
| C+ | SDDR 0.2 | 3 | CE |
| U3 | uniform over available historical tasks | 3 | CE |
| D | SDDR 0.1 | none | CE and replay-only OPSD |
| D+ | SDDR 0.2 | 3 | CE and replay-only OPSD |
| Temp-only | SDDR 0.2 | none | CE |
| Cap-only | SDDR 0.1 | 3 | CE |

SDDR uses epsilon 0.25, falling back to the full degradation mass when no compatible task exists. U3 ignores tau, epsilon and all degradation values in its sampling weights. Cap3 uses max(3, ceil(11/h)) for h past tasks. Record pre-cap probabilities and draws, overflow positions and actual source counts after allocation. Capped selection retains the v6 redistribution rule. For D and D+ use the original compatibility and strict quality checks, auxiliary weight 0.2, JSD beta 0.5, rollout temperature 0.5, top-p 1, at most 64 continuation tokens and encoded length strictly below 1,024. No source-once or counterfactual gate. CE arms require zero rollouts, teacher calls and effective JS.

## Outcomes and paired analyses

Use unrounded strict counts per task. Acc averages final accuracies and Learn averages diagonal accuracies. Hist and BWT average the first 37 final accuracies and final-minus-diagonal differences respectively. Positive forgetting clips each diagonal-minus-final difference at zero. Report the mean, and means of the largest 1, 3, 4, 5 and 10 drops in percentage points. Report the full grid, sample SD across seeds, seedwise differences, per-order means, worst order and leave-one-seed, leave-one-order and leave-one-task summaries. The task influence calculation drops the same canonical task in every order. Tasks and permutations do not constitute independent training seeds.

Estimate C+ minus C, D+ minus D, D+ minus C+, D minus C, (D+ minus C+) minus (D minus C), and C+ minus U3 within matched Llama order and seed. Report the two B-only components against C and C+ and Qwen B C+ minus C separately. Report wall, training, monitor and evaluation times, memory and actual generation burden. Training includes monitoring. Keep failures and incomplete pairs visible. Do not impute missing outcomes.

For each historical source and stage, flip one of the five current monitor observations with all other inputs fixed. Count each possible probe once. Binary outcomes allow equivalent flips to be grouped by multiplicity in older records. Reinitialize the first observed peak under each counterfactual. Compute total variation of the initial source probabilities, before finite-memory allocation and cap redistribution. Verify the bound a tanh(1/(4 m tau)) with m=5 and a equal to the softmax mass. Uniform U3 has a=0. Report numerical violations above 1e-12 and changes in the weak ranking. Measure concentration by the sum of squared shares and effective count by its reciprocal for probabilities and actual draws. Correlations are descriptive. Archived v7 Joint has a different sampling stream and may additionally change one slot.

## Independent inference

After training, evaluate [51 final adapters in each of three modes](../../configs/v6_final/evaluation_matrix.csv), including six historical adapters. Do not update parameters. E0 uses formal examples and original decoding. E1 uses the same examples with a 64-token ceiling and no short-answer override. E2 applies that fixed ceiling to the [fresh split](../../configs/v6_final/fresh_manifest.json) from CITB revision bf50533b5bced4c388691ecc75e26773da96b3fd, seed 62027. Exclude both streams' stripped instruction/input pairs used for training or formal evaluation. Report E0 reproduction deltas and E1 versus E2 over shared tasks. Also retain the 38-task E0 and E1 scores. Report supported-class macro-F1, balanced accuracy, recall and support where label structure permits. These are post-training diagnostics only.

## Execution and stopping

The detached controller holds a process lock, keeps all attempts and supports --resume at atomically committed task boundaries. Permit at most two retries for transient or allocation errors, using the inherited evaluation batch fallback without modifying training. No retries for low scores. Continue independent work after an isolated error. On successful completion stop with status completed and auto_continue false. Keep all adapter, optimizer, prediction and checkpoint assets private. Publish only reviewed aggregate records and source code. No new phases, hyperparameter search or automatic shutdown.
