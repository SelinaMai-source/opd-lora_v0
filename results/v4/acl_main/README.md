# Results and evidence

The main ledger contains 170 completed runs. The three new capped runs are reported only in the failure analysis. The [experimental protocol](../../../docs/protocol.md) describes the methods, task streams, selection procedure and limitations.

## Paper tables

| Comparison | Design | Main evidence | LaTeX |
|---|---|---|---|
| Table 1 | Llama, Order A, three seeds, 13 methods | [Main comparisons](report.md#table-1--llama--order-a--seeds-456-789-42) | [table1.tex](../../latex/table1.tex) |
| Table 2 | Llama, Order A, five seeds, five methods | [Ablations](report.md#table-2--five-seed-ablation--seeds-456-789-42-2024-2025) | [table2.tex](../../latex/table2.tex) |
| Table 3a | Qwen, Order A, three seeds | [Transfer across models](report.md#table-3a--qwen--order-a--seeds-456-789-42) | [table3a.tex](../../latex/table3a.tex) |
| Table 3b | Llama, Order B, three seeds | [Transfer across orders](report.md#table-3b--llama--order-b--seeds-456-789-42) | [table3b.tex](../../latex/table3b.tex) |

The [full report](report.md) includes secondary metrics and paired comparisons. Its [JSON counterpart](report.json) contains measurements, summary statistics, frontiers and mechanism diagnostics. The section keys for the four tables are `main`, `core`, `qwen` and `shuffled`.

## How to read the measurements

- [runs.csv](runs.csv) gives one row per run with its method, seed, order, backbone and aggregate scores. Accuracy is a fraction. Time excludes formal evaluation.
- [tasks.csv](tasks.csv) joins on `run_id`. Divide `diagonal_strict_correct` or `final_strict_correct` by `n_eval` to recover the acquisition or final task accuracy. Task indices start at zero. Empty training fields indicate unavailable measurements.
- [Scope selection](../stage1/README.md) used 36 runs. The [follow-up plan](plan.json) covers 134 more. The [training-monitor comparison](calibration/README.md) informed a [single weight](lambda_decision.json). See [sensitivity](sensitivity.md) and [per-seed scores](sensitivity.json) for all three settings.
- [Execution provenance](provenance.json) documents retries. [CLoRA](clora_amendment.json) and [SLoRA](slora_amendment.json) used compact cross-entropy on selected long-stream runs after memory failures. The source aliases are `screen`, `main`, `compact-clora`, `compact-slora` and `cap3`. Historical fields such as `git_sha` contain these aliases. Input, configuration and measurement checksums retain their original meaning. Historical manifest digests refer to the original registration objects.
- The FOREVER run at seed 42 on Qwen and InstrDialog++ had 2/1,890 strict matches and 1,857 blank or whitespace decodes. Its inclusion substantially lowers the mean. The failure mechanism remains uncertain.

## Diagnostics

[Time and accuracy](frontier.svg) show three-seed means on Llama, Order A. [Step 5](step5_diagnostics.md) reports six separate diagnostic runs using seed 456. The gates change which examples and batches enter each statistic.

![Fraction of negative gradient cosines and replay divergence distributions](mechanisms.svg)

## Order B failure analysis

[Per-task changes](order_b_tasks.md) identify a drop in final accuracy on InstrDialog++. The [paired error analysis](order_b_diagnostics/error_cases.md) examines seven tasks selected after seeing the losses. It includes 24 example predictions and describes limitations of the five-example monitors.

| File | Unit of observation |
|---|---|
| [Stage metadata](order_b_diagnostics/stage_task_metadata.csv) | One task at each of 38 stages |
| [Monitor scores](order_b_diagnostics/monitor_trajectory.csv) | Per-seed seen-task trajectories and means |
| [Late replay and distillation](order_b_diagnostics/late_stage_replay_opsd.csv) | Stage totals and source-level counts |
| [Cap3 protocol](order_b_cap3/protocol.json) | Allocation rule, fixed temperature and sampler checks |
| [Cap3 report](order_b_cap3/report.md) | Matched effects against two controls and concentration in the last five stages |
| [Cap3 summary](order_b_cap3/summary.json) | Three new runs only |
| [Paired metrics](order_b_cap3/metrics.json) | Three new runs and six existing controls |
| [Task outcomes](order_b_cap3/tasks.csv) and [replay counts](order_b_cap3/replay.csv) | 342 rows each across the nine runs |

Cap3 improves all three seeds against the uncapped policy. The 4.22-point mean improvement is partial. The average gap to SDDR + CE remains 4.41 points. All conditions use τ = 0.1.
