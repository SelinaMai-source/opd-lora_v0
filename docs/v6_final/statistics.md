# Paired statistics for controlled v6

## Reproducing the tables

From the repository root, the following CPU command reads the verified run summaries and integer task counts in the chosen export directory. It replaces only derivative statistical tables. Pass a copy of the two input CSV files in a new directory for an independent check.

```bash
python -B -m scripts.v6_final.stats results/v6_final
```

The analysis uses the [training matrix](../../configs/v6_final/experiment_matrix.csv), [v6 archive matrix](../../configs/v6/phase1_matrix.csv) and [task orders](../../configs/v6_final/order_manifest.json). Every row is checked against its run identity, origin, seed, backbone, order, configuration digest, task name and evaluation sample count. The export rejects duplicated cells, invalid correct counts and disagreement with the original run summaries.

The 15 v6 Llama B runs appear exactly once, with origin `v6` and batch 0. Six of those runs supply C and D in the Llama B factorial comparisons. S, M and M+ are historical comparisons on B. The 51 registered runs use origin `v6-final`. Qwen is analyzed separately on B. The v7 trajectories belong only to the separate mechanism study. Training scores here come from the original diagonal and terminal evaluations. The later E0, E1 and E2 predictions have their own tables.

## Measurements

Strict scores are reconstructed from integer correct counts and denominators using rational arithmetic. Only the exported values are converted to decimal representations of binary64 numbers. Task means give each task equal weight. In the statistical exports a field ending in `_pp` gives a level on a 0–100 scale or a signed difference in percentage points. Negative BWT is possible. The base exports `runs.csv` and `tasks.csv` retain v6 fractional scores.

For task $i$, let $d_i$ be accuracy immediately after learning and $f_i$ be terminal accuracy. Acc averages $f_i$ and Learn averages $d_i$ over 38 tasks. Hist averages $f_i$ and BWT averages $f_i-d_i$ over the 37 historical tasks. The final task has no later training. The per-task drop is

$$p_i = 100\\max(0,d_i-f_i).$$

PositiveForgetting is the mean of the 37 drops, including zeros. Tail1, Tail3, Tail4, Tail5 and Tail10 average the largest 1, 3, 4, 5 and 10 drops within each run. Tail1 is the maximum. A lower drop is favorable. Compare Learn jointly with the drop metrics, since a low initial score can leave little room for a decline. No estimate of intermediate peak forgetting is available.

Token F1 and ROUGE-L use the recorded terminal **example** means. The exposure and cost fields retain the original units. Rollouts count attempts, rollout_tokens counts generated tokens, teacher_calls counts teacher scoring batches, and effective_js counts examples that contributed JS. Training seconds include monitoring. Evaluation seconds cover the original evaluations. Wall seconds include the recorded runtime of training attempts, model loading, evaluation and export. Peak VRAM is in GiB.

## Matching and uncertainty

Comparisons are within the same backbone, task order and training seed. Every ordinary contrast uses the left arm minus the right arm for every field. Positive accuracy differences and negative forgetting differences favor the left arm. The preregistered contrasts are distinguished from additional descriptive pairings in the [preregistration](preregistration.md).

| Column in interaction_2x2.csv | Within-seed calculation |
|---|---|
| Delta_sampling | C+ − C |
| Delta_sampling_OPSD | D+ − D |
| Delta_OPSD | D+ − C+ |
| Delta_OPSD_base | D − C |
| Interaction | (D+ − C+) − (D − C) |
| Cplus_minus_U3 | C+ − U3 |

For accuracy, a positive Interaction means the change from adding OPSD was more favorable with stabilized sampling. Both OPSD effects can still be negative. Each effect requires only its own constituent arms. For instance, C+ versus U3 remains available without D+.

Each summary first forms a per-seed observation. For a single order that observation is the arm value or its within-seed contrast. CD equally averages the two new orders within seed. BCD equally averages all three orders within seed. A pooled seed enters only when every required arm and order is observed for it. These observations then receive equal seed weight. Sample SD divides by $n-1$ and is absent for fewer than two seeds. There are three distinct training seeds, even when a BCD contrast uses nine matched cells per side. Tasks and permutations do not enlarge the independent training-seed count. Descriptive win counts use exact signed changes for strict scores. No statistical significance or universal ordering is inferred from these three seeds.

## Export guide

| File | Unit and interpretation |
|---|---|
| [coverage.csv](../../results/v6_final/coverage.csv) | One row per registered or historical run. A zero in complete means there is no verified outcome in this export. Consult the failure log to distinguish a recorded failure from pending work. |
| [tail_sensitivity.csv](../../results/v6_final/tail_sensitivity.csv) | One row for every verified run with all ten strict metrics. |
| [paired_comparisons.csv](../../results/v6_final/paired_comparisons.csv) | One orientation of each available method pair on each backbone and order, for each seed. The left and right columns identify the arms even when the name includes a hyphen. Incomplete pairs have blank differences. |
| [interaction_2x2.csv](../../results/v6_final/interaction_2x2.csv) | Llama arm values and six effects by order, seed and metric. Each unavailable value remains blank. |
| [order_averaged_seeds.csv](../../results/v6_final/order_averaged_seeds.csv) | Per-seed means used for CD and BCD. |
| [summary.csv](../../results/v6_final/summary.csv) | Method levels or paired effects by backbone, order set and metric. The sample counts are n and expected. Wins, ties and losses apply to two-arm score contrasts only. |
| [worst_order.csv](../../results/v6_final/worst_order.csv) | Least favorable raw order mean or signed effect in CD or BCD. The minimum is used for accuracy and BWT, the maximum for positive forgetting and tails. All tied orders are retained. All required seed and order cells must be present. |
| [leave_one_out.csv](../../results/v6_final/leave_one_out.csv) | Recomputed means after omitting one training seed or one task permutation. |
| [B](../../results/v6_final/leave_one_task_B.csv), [C](../../results/v6_final/leave_one_task_C.csv), [D](../../results/v6_final/leave_one_task_D.csv), [CD](../../results/v6_final/leave_one_task_CD.csv), [BCD](../../results/v6_final/leave_one_task_BCD.csv) | Task deletion diagnostics by order set, indexed by the same canonical task ID throughout. |

The deletion analyses recompute the endpoint means and contrasts with the indicated omission. They keep every trained model and its predictions fixed. Removing a task from the analysis preserves the original stage roles. Omitting a historical task leaves 36 historical scores. Omitting the last task leaves all 37 historical scores. The tail rankings are recomputed after exclusion in each run, then differences and means are taken. Training cost does not have a counterfactual task-deletion value. The input task file only has strict correct counts, so task deletion is confined to the ten strict metrics.

Intermediate exports can have missing cells. An empty score is never replaced with zero. Single-order means and deletion summaries show the available sample size, and every paired estimate uses matched observations only. Differences between means for unequal sets of seeds need not reproduce a paired contrast. The analysis never selects the most favorable deletion as the primary estimate.
