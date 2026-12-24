# Experimental protocol

The unit of comparison is a complete continual training run on one ordered stream. The [run ledger](../results/v4/acl_main/runs.csv) has 170 entries. Join it to the [task ledger](../results/v4/acl_main/tasks.csv) on `run_id` for 4,845 task records. Three additional [capped replay runs](../results/v4/acl_main/order_b_cap3/summary.json) address an exploratory failure analysis. Their six paired controls already appear in Table 3b.

## Which runs enter each comparison?

Every group in the first seven rows includes **both streams**. The three original training seeds are 456, 789 and 42. Llama denotes Llama 3.1 8B Instruct. Qwen denotes Qwen2.5-7B-Instruct.

| Group | New runs | Model and order | Conditions |
|---|---:|---|---|
| Initial screen | 36 | Llama A | R+CE, U+CE, SDDR+CE, SDDR+vanilla OPSD and the two gated scopes, three seeds |
| Weight calibration | 12 | Llama A | Replay-only at λ = 0.5 and 1.0, three seeds |
| Baselines | 48 | Llama A | SFT, R+OPSD and six external adaptations, three seeds |
| Additional seeds | 20 | Llama A | The five Table 2 methods, seeds 2024 and 2025 |
| Model transfer | 24 | Qwen A | R+CE, SDDR+CE, FOREVER and Replay-only, three seeds |
| Order transfer | 24 | Llama B | Same four methods and three seeds |
| Diagnostics | 6 | Llama A | R+OPSD, SDDR+vanilla OPSD and Replay-only, seed 456 |
| Failure analysis | 3 | Llama B | Replay-only with Cap3 on InstrDialog++ only, three original seeds |

The [table data](../results/v4/acl_main/report.json) use keys `main`, `core`, `qwen` and `shuffled` for Tables 1, 2, 3a and 3b. Table 1 combines the three-seed screen and baseline comparisons. Table 2 pools the original three seeds and the two additional seeds only for `r_ce`, `u_ce`, `sddr_ce`, `sddr_vanilla` and `sddr_replay`. The diagnostics are independent reruns with logging enabled. There is no Qwen × Order B cell.

### Selection and reuse

The initial screen used formal evaluation results. A gated scope had to exceed both U+CE and SDDR+CE in three-seed mean Acc on each stream. Replay-only passed this screen. The original three seeds therefore provide evidence used in selection as well as reporting.

Only the replay-only distillation weight was calibrated. The six λ = 0.2 runs came from the initial screen. The [calibration record](../results/v4/acl_main/calibration/calibration_review.json) ranks candidates by final **training-monitor** accuracy, averaged equally over tasks within each stream, seeds and streams. Ties favor the smaller weight.

| λ | 0.2 | 0.5 | 1.0 |
|---|---:|---:|---:|
| Mean monitor accuracy | 0.42368 | 0.41930 | 0.42281 |

The selected weight was 0.2 throughout the follow-up. These monitors also influence replay, so their scores are adaptive. The narrow calibration margin and the [formal results for all weights](../results/v4/acl_main/sensitivity.json) matter when interpreting the choice.

## Data and budget

[Rebuild the data](resources.md) from the two CITB task lists. All 19 InstrDialog tasks also occur in the 38-task InstrDialog++ stream. Report the streams separately. Each uses its own fixed task list as Order A. [Order B](../scripts/v4_order.py) applies one seeded permutation per stream, using 2027 and the stream name. The permutation is shared across methods and training seeds. The original task ID anchors the 45/5 split, current permutation and task-local memory sampling. The stage determines which earlier tasks can supply replay.

| Quantity per run | InstrDialog | InstrDialog++ |
|---|---:|---:|
| Tasks | 19 | 38 |
| Fit inputs | 855 | 1,710 |
| Training-only monitor inputs | 95 | 190 |
| Held-out evaluation inputs | 950 | 1,890 |
| Presentations | 1,053 | 2,117 |
| Historical slots for rehearsal | 198 | 407 |
| Optimizer steps | 527 | 1,059 |
| Evaluated task and stage pairs | 37 | 75 |

Each task supplies 50 training rows. A deterministic split with seed 456 reserves five for monitoring before fitting, memory selection or synthesis. A stage consists of one pass over a presentation list with batch size two. The first uses 45 current inputs and 23 updates. Each later stage uses 45 current and 11 historical presentations, or 11 repeats of current rows for methods without rehearsal, for 28 updates. The realized historical fraction is 11/56. A seeded repeat fills any shortfall in the standard memory.

The **custom** evaluation sets preserve the first ten source rows of each task and extend in source order to at most 50. The construction deduplicates stripped instruction and input pairs per task and excludes pairs used in the training pools of either stream. Tasks 1549 and 459 have 42 and 48 evaluation examples, respectively. All others have 50. Exact prompt filtering does not rule out paraphrases or pretraining overlap.

## Training

The backbone is frozen and uses BF16. The [LoRA wrapper](../core/models/lora_wrapper.py) targets query and value projections with rank 16, scaling parameter α = 32 and dropout 0.05. Fixed adapter-dependent signs multiply the inputs and outputs of the low-rank path. The default adapter has 6,815,744 trainable parameters on Llama and 5,046,272 on Qwen. All evaluated methods deploy one adapter and require no task ID at inference. The training configuration uses AdamW at 2 × 10⁻⁴ with weight decay 0.01 and a 2,048-token sequence limit. The shared adapter step records gradient norms without clipping. Both models use their native chat template and termination tokens.

### Selecting replay

The standard memory retains ten fit examples per task, sampling across distinct input strings. The [selector](../methods/v4_replay.py) and the distillation gate make separate decisions.

- **R** samples uniformly from pooled history.
- **U** allocates six slots to uniform sampling of format-compatible history and five to the most degraded source, excluding rows already selected. It falls back to remaining history when necessary. U retains its own output-format classification.
- **SDDR** computes each task's mean response length by first averaging word counts over each input's references. A task is short if a strict majority of these input means are at most three words. Two tasks are compatible when their shape matches and the ratio of their mean lengths is at most two. The implementation also handles zero-length references.

After a stage, the model scores the five monitor examples for each seen task. At the next stage, let `d[i]` be the nonnegative loss from task `i`'s best monitor accuracy to its latest score. Let `C` contain compatible sources among the tasks with remaining memory. With τ = 0.1 and ε = 0.25, the task distribution for a draw is

```text
p(i) = (1 − ε) softmax(d / τ)[i] + ε 1[i in C] / |C|.
```

For empty `C`, all mass goes to the softmax. Sample one remaining example uniformly within the chosen task, remove it from the current draw pool and recompute the probabilities over active sources. The monitor changes in increments of 0.2. Small changes in training can therefore change subsequent replay substantially.

### On-policy self-distillation

The [CE and OPSD training step](../baselines/basic_baselines/ce_opsd/method.py) samples a reference for supervised cross-entropy on each presentation. With distillation enabled, examples whose supervised encoding reaches 1,024 tokens remain CE-only. Scope selection runs before generation.

| Method ID | Replay | Eligible presentations below the length cutoff | Sampling temperature | Quality gate |
|---|---|---|---:|---|
| `r_opsd` | R | All | 1.0 | Off |
| `sddr_vanilla` | SDDR | All | 1.0 | Off |
| `sddr_current_replay` | SDDR | Current and compatible history | 0.5 | On |
| `sddr_replay` | SDDR | Compatible history | 0.5 | On |

The student samples up to 64 new tokens with top-p 1. A reference maximizing token F1 with that rollout supplies the teacher answer. ROUGE-L and then original reference order break ties. Gated runs require nonempty texts, positive F1 and a longer-to-shorter word-count ratio at most four. Rejected rows retain CE.

The frozen base model with the adapter disabled receives a reference-conditioned prompt. On the student's sampled continuation, the [loss](../methods/opsd.py) averages an equal-mixture Jensen–Shannon divergence over tokens, then over active examples. The update minimizes CE + λ × OPSD. With no active example, only CE contributes. Sampling temperature affects generation. There is no additional temperature on the divergence. Comparisons with vanilla OPSD change both selection and sampling temperature.

## Baseline adaptations

The [common interface](../baselines/v4_external.py) matches presentation and primary update counts. It leaves method-specific shuffling, reference sampling, auxiliary state and extra forward passes in place. Results measure these local adaptations on this protocol. [Resources and references](resources.md) identify the upstream work.

| Method | Adaptation |
|---|---|
| SFT | Supervised current-task training, including current repeats after stage one. |
| [SDFT](../baselines/sdft/ema.py) | An EMA adapter with decay 0.99 conditions on a demonstrated answer. One student rollout per presentation at temperature 1, capped at 64 tokens. Forward KL on nonempty rollouts replaces CE. |
| [KPIG](../baselines/kpig/method.py) | Retains the ten lowest full-minus-masked CE scores per task, with mask fraction 0.3. Samples 11 historical presentations. A previous-adapter snapshot supplies the masked JSD target for both current and historical rows during rehearsal, weighted by 0.3. |
| [FOREVER](../baselines/v4_history.py) | Accumulated LoRA displacement triggers replay. Four initial updates calibrate the schedule. Replay draws from memory stratified by answer. Unused historical slots are consumed at stage end. A drift-dependent penalty anchors replay to the adapter at stage entry. |
| [SERS](../baselines/v4_history.py) | The frozen model infills masked fit inputs. Filtering and SimCSE clustering select at most ten synthetic records per task. The model revises pseudo-labels and uses a sliced Wasserstein estimate to scale regularization. Historical memory contains synthetic examples. |
| [CLoRA](../baselines/clora/method.py) | Adds a quadratic penalty on the LoRA factors projected onto fixed random orthogonal input and output bases with 128 columns, using unit regularizer weight. |
| [SLoRA-Pre](../baselines/v4_subspace.py) | Selects a rank for each stage increment using overlap with an approximate frozen reference subspace. Combines the retained increment with the previous operator and truncates to rank 16. Clears Adam moments when the basis changes. |

Two long-stream runs encountered memory errors at zero-based stage 27. All three CLoRA runs on InstrDialog++ and SLoRA seeds 789 and 42 on that stream used a compact loss path for sequences of at least 1,024 tokens. It selects non-ignored shifted logits before conversion to FP32. Batch size, samples, loss target and update count were retained. The completed SLoRA seed 456 kept its earlier implementation. Failed attempts consumed an additional 17.6 minutes, excluded from successful-run training time.

## Evaluation and inference

Greedy decoding uses left padding, initial batch size eight and a 64-token ceiling. The [evaluator](../core/evaluate.py) sets shorter caps from the task's reference set, eight for step-form answers and 16 if every normalized reference has at most six words. This uses privileged task-level length information consistently across methods. Long prompts are left-truncated to retain the assistant boundary, losing some initial context on 42 prompts of task 598. Strict accuracy uses the shared [normalization](../core/normalize_answer.py) and accepts a match to any reference. It can penalize valid paraphrases, especially on generation tasks.

For task `j`, let `L[j]` be its accuracy immediately after training and `F[j]` its accuracy after the last task. Each task is evaluated on arrival and at the end, with the final task evaluated only once.

| Metric | Aggregation |
|---|---|
| Acc | Mean `F[j]` over all tasks |
| Hist | Mean `F[j]` over all but the last task |
| Learn | Mean `L[j]` over all tasks |
| BWT | Mean `F[j] − L[j]` over all but the last task |
| Diagonal drop | Mean `max(0, L[j] − F[j])` over all but the last task |
| Token F1 and ROUGE-L | Final example-level means |
| Task-aware Acc | Macro mean using the auxiliary task-specific scorer |

Sparse evaluation cannot recover peak forgetting or pinpoint an intermediate drop on the evaluation set. Training monitors have a different sample and purpose. Report full seed-set means and sample standard deviations. Five-seed comparisons use paired differences at matched model, order, stream and seed. The [analysis](../scripts/acl_metrics.py) enumerates all 5⁵ paired bootstrap samples for percentile intervals and uses an exact two-sided signed-rank test with zero differences removed and ties assigned average ranks. Five nonzero pairs allow a minimum two-sided p-value of 0.0625. The comparisons are exploratory given selection, multiplicity and small seed sets.

## Interpretation limits

- Qwen with FOREVER on InstrDialog++ scored 0.11% at seed 42. Of 1,890 decoded answers, 1,857 were blank or whitespace. This run is retained in the three-seed mean. Its cause remains unresolved.
- The six diagnostic runs measure cosine similarity between CE and weighted OPSD gradients on batches with nonzero norms. Source-specific JSD summaries average over active presentations. The gate changes the populations entering both statistics. These measurements cover Order A and seed 456 only.
- On Order B, InstrDialog++, the CE and Replay-only runs shared the current examples, memory pools and 407 replay positions per seed. Only 102, 102 and 114 positions drew the same example across the two methods. Their difference combines direct optimization effects with changes in later sampling. The seven focus tasks were selected after observing the largest losses.
- **Cap3** keeps the earliest draws up to the cap and reroutes excess positions using the same SDDR distribution over remaining eligible sources. With `h` prior tasks, the cap is `max(3, ceil(11 / h))` for `h > 0`. The first three nonempty replay stages allow 11, 6 and 4 draws per source. The paired improvement over uncapped Replay-only was 4.22 percentage points across three seeds, leaving a 4.41-point gap to SDDR+CE. This tests a cap at fixed τ = 0.1. It cannot identify a causal effect of τ alone.
