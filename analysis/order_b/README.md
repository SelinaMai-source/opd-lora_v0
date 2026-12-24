# Order B failure analysis

The [paired report](../../results/v4/acl_main/order_b_diagnostics/error_cases.md) and its three CSVs are included for inspection without running a model. The seven tasks were selected after comparing terminal scores. Their average decline is conditional on that selection.

## Rebuild from completed experiments

Run the following command from the repository root after preparing the assets and completing the relevant Order B runs. The example uses the [asset layout](../../docs/resources.md) and training output directory.

~~~bash
python analysis/order_b/extract.py \
  --runs-dir outputs/runs \
  --stream "$ACL_ROOT/benchmark/v4_order_b/instrdialogpp/citb_cl_38_random_tasks_train50_eval50_multiref.json" \
  --tokenizer "$ACL_ROOT/models/Meta-Llama-3.1-8B-Instruct" \
  --output outputs/order_b_diagnostics
~~~

The script discovers exactly one completed directory per `v4_shuffled_{method}_instrdialogpp_seed{seed}` for `sddr_ce`, `sddr_replay` and `r_ce` at seeds 456, 789 and 42. It checks the stream, holdout indices and identities, paired inputs, logged counts, source-specific memory membership and monitor peaks. Leave Python assertions enabled. Use a new or empty output directory.

The input directories must retain `final_metrics.json`, all 38 pairs of `segment_NNN/{train,eval}_metrics.json` and `eval_debug/eval_segment_037.json.gz`. These detailed logs and full predictions are generated during training and evaluation and are excluded from the review package. The aggregate results alone cannot reconstruct them. Extraction runs offline on CPU. It loads the local tokenizer only to distinguish length-filtered items when sampled counts differ from eligible counts. It does not load model weights or generate predictions.

## File conventions

- `stage_task_metadata.csv` covers all 38 tasks. For each of 45 fit examples the mean answer length averages over references. A task is short when more than half its examples have at most three words on average. Compatibility uses matching shape and a mean-length ratio of at most two. `sample_golds_3` takes first references in input order, preferring three distinct answers and filling from remaining rows if needed.
- `monitor_trajectory.csv` has 4,674 rows. `is_focus` marks the seven tasks. `monitor_acc` uses the five fixed training holdouts. `best_historical_accuracy` is the previous peak, initialized with the first observation. `peak_monitor_acc` includes this stage. `degradation_score` is the updated peak minus current accuracy. `selector_degradation_pre` is the previous stage's degradation and remains blank for the current task. `all_seen_mean` weights tasks equally, omitting unavailable values.
- `late_stage_replay_opsd.csv` has 636 rows. `A_stage` summarizes stages 28–37 and includes the full source histogram as JSON. Length and scope skips cover all presentations. `B_stage` covers individual sources and their union `focus_7` at those stages. `B_window` aggregates inclusive stages 33–37 and 0–37. A blank `opsd_effective` with `opsd_effective_exact=0` indicates that only the lower and upper bounds are identifiable. Compute the joint bound directly from `focus_7`. Summing the seven marginal bounds can overstate the range.
- `error_cases.md` gives the paired counts, classification rules, seed-wise label modes, monitor changes, replay allocation and a seeded sample of terminal predictions. The `r_ce` runs provide a third prediction in each example. All stage and example indices are zero based.
