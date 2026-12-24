# Failure analysis · Per-task replay cap on Order B

Across three seeds, Cap3 changed final accuracy by **+4.22 percentage points** relative to Replay, with improvements in 3/3 seeds. The mean difference from CE was -4.41 percentage points.

This follow-up changes only the per-task replay cap in SDDR Replay. Table 3b remains unchanged. All three conditions use Llama 3.1 8B Instruct on InstrDialog++ with order B, τ = 0.1 and ε = 0.25. CE denotes SDDR with cross-entropy, Replay denotes replay-only OPSD, and Cap3 adds the cap to Replay. Stage 0 has no replay. To keep 11 replay slots per subsequent stage, the cap is 11, 6 and 4 at stages 1, 2 and 3, respectively, and 3 from stage 4 onward.

At each stage, SDDR first samples a replay schedule using the current model's monitor scores. Cap3 retains the earliest draws from each source up to its limit. For overflow slots, it samples without replacement from sources with remaining capacity using the same SDDR rule. Subsequent stages use the updated trajectory and can draw different examples.

## Final metrics

Acc, Hist and Learn are unweighted task means in percent. BWT is in percentage points. The seven focus tasks were selected post hoc because Replay trailed CE by over 25 percentage points in final accuracy on each in the original order B comparison. They are not an independent validation set.

| Seed | Condition | Acc | Hist | Learn | BWT | Focus Acc | Effective OPSD / sampled |
|---:|---|---:|---:|---:|---:|---:|---:|
| 456 | CE | 44.01 | 43.90 | 44.84 | -0.86 | 81.71 | 0.0 / 0.0 |
| 456 | Replay | 37.78 | 37.50 | 44.58 | -6.99 | 58.29 | 150.0 / 230.0 |
| 456 | Cap3 | 40.34 | 40.14 | 43.71 | -3.46 | 57.71 | 147.0 / 209.0 |
| 789 | CE | 40.41 | 40.21 | 45.23 | -4.95 | 79.71 | 0.0 / 0.0 |
| 789 | Replay | 34.22 | 33.85 | 44.93 | -10.99 | 38.57 | 145.0 / 206.0 |
| 789 | Cap3 | 42.97 | 42.84 | 43.50 | -0.54 | 84.00 | 149.0 / 205.0 |
| 42 | CE | 41.71 | 41.54 | 46.41 | -4.82 | 82.29 | 0.0 / 0.0 |
| 42 | Replay | 28.23 | 27.70 | 44.52 | -16.73 | 34.00 | 138.0 / 197.0 |
| 42 | Cap3 | 29.59 | 29.09 | 44.62 | -15.44 | 47.43 | 152.0 / 215.0 |
| Mean | CE | 42.05 | 41.88 | 45.50 | -3.54 | 81.24 | 0.0 / 0.0 |
| Mean | Replay | 33.41 | 33.02 | 44.68 | -11.57 | 43.62 | 144.3 / 211.0 |
| Mean | Cap3 | 37.63 | 37.35 | 43.95 | -6.48 | 63.05 | 149.3 / 209.7 |

## Paired differences

Cap3 minus the same-seed control, in percentage points.

| Seed | Control | ΔAcc | ΔHist | ΔLearn | ΔBWT | ΔFocus Acc |
|---:|---|---:|---:|---:|---:|---:|
| 456 | Replay | +2.57 | +2.64 | -0.86 | +3.52 | -0.57 |
| 789 | Replay | +8.75 | +8.99 | -1.43 | +10.45 | +45.43 |
| 42 | Replay | +1.35 | +1.39 | +0.10 | +1.29 | +13.43 |
| Mean | Replay | +4.22 | +4.34 | -0.73 | +5.09 | +19.43 |
| 456 | CE | -3.67 | -3.77 | -1.13 | -2.60 | -24.00 |
| 789 | CE | +2.56 | +2.63 | -1.73 | +4.40 | +4.29 |
| 42 | CE | -12.13 | -12.45 | -1.79 | -10.62 | -34.86 |
| Mean | CE | -4.41 | -4.53 | -1.55 | -2.94 | -18.19 |

## Seven focus tasks

Mean final accuracy across seeds in percent. The last column is in percentage points.

| Task | CE | Replay | Cap3 | Cap3 − Replay |
|---|---:|---:|---:|---:|
| task636 | 81.33 | 42.00 | 66.00 | +24.00 |
| task576 | 70.00 | 20.00 | 43.33 | +23.33 |
| task611 | 61.33 | 34.67 | 40.67 | +6.00 |
| task1607 | 90.00 | 61.33 | 62.00 | +0.67 |
| task298 | 89.33 | 62.00 | 84.67 | +22.67 |
| task766 | 85.33 | 34.67 | 79.33 | +44.67 |
| task1500 | 91.33 | 50.67 | 65.33 | +14.67 |

## Replay in the final five stages

For stages 33–37, top share averages the largest single-source count divided by 11. Sources is the mean number of distinct source tasks per stage. Focus draws and OPSD counts are totals over the five stages. Mean rows average over seeds.

| Seed | Condition | Top share | Sources | Focus draws / 55 | Effective OPSD / sampled |
|---:|---|---:|---:|---:|---:|
| 456 | CE | 43.64% | 6.00 | 18.0 | 0.0 / 0.0 |
| 456 | Replay | 49.09% | 5.00 | 14.0 | 22.0 / 35.0 |
| 456 | Cap3 | 27.27% | 7.00 | 21.0 | 26.0 / 36.0 |
| 789 | CE | 34.55% | 7.00 | 23.0 | 0.0 / 0.0 |
| 789 | Replay | 50.91% | 5.60 | 13.0 | 23.0 / 38.0 |
| 789 | Cap3 | 27.27% | 7.60 | 19.0 | 22.0 / 32.0 |
| 42 | CE | 45.45% | 6.20 | 10.0 | 0.0 / 0.0 |
| 42 | Replay | 47.27% | 5.60 | 13.0 | 27.0 / 38.0 |
| 42 | Cap3 | 25.45% | 6.80 | 20.0 | 27.0 / 40.0 |
| Mean | CE | 41.21% | 6.40 | 17.0 | 0.0 / 0.0 |
| Mean | Replay | 49.09% | 5.40 | 13.3 | 24.0 / 37.0 |
| Mean | Cap3 | 26.67% | 7.13 | 20.0 | 25.0 / 36.0 |

For each seed, the run audit matched current examples, memory pools, monitor splits, replay insertion positions and 1,890 final prompts with their references. The cap can change the replay content, subsequent monitor feedback and distillation examples. All three seeds use the same task order. These differences estimate the overall effect of the cap for this order. Because τ is fixed across conditions, they cannot isolate its causal effect.

[Per-task data](tasks.csv) · [Stage allocations](replay.csv) · [Metrics](metrics.json)
