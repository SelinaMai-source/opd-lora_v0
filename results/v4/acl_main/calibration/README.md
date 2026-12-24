# Selection of the distillation weight

The training monitors favored **λ = 0.2**. This screen reused six Stage 1 runs and added 12 runs.

## Monitor scores

All candidates share the same five held-out training examples per task. These examples also guide the selector. Final monitor accuracy is averaged over tasks, seeds and streams in that order, with ties favoring smaller weights. The [selection record](calibration_review.json) precedes the formal comparison.

| λ | InstrDialog | InstrDialog++ | Stream mean |
|---:|---:|---:|---:|
| 0.2 | 39.30% | 45.44% | 42.37% |
| 0.5 | 36.49% | 47.37% | 41.93% |
| 1.0 | 37.19% | 47.37% | 42.28% |

## Selected weight and controls

Acc is macro-averaged final exact match. Differences in percentage points pair the selected condition with each control by seed. These comparisons are exploratory.

| Stream | Selected Acc ± SD | Control | Control Acc | 456 | 789 | 42 | Mean difference | Wins |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| InstrDialog | 37.44% ± 1.92% | U + CE | 36.77% | -4.95 | +3.37 | +3.58 | +0.67 | 2/3 |
| InstrDialog | 37.44% ± 1.92% | SDDR + CE | 36.60% | -1.37 | +0.32 | +3.58 | +0.84 | 2/3 |
| InstrDialog | 37.44% ± 1.92% | Vanilla OPSD | 38.42% | -6.00 | +1.05 | +2.00 | -0.98 | 2/3 |
| InstrDialog++ | 42.97% ± 2.31% | U + CE | 42.72% | -0.72 | +1.78 | -0.30 | +0.25 | 1/3 |
| InstrDialog++ | 42.97% ± 2.31% | SDDR + CE | 42.79% | -0.03 | +3.06 | -2.47 | +0.18 | 1/3 |
| InstrDialog++ | 42.97% ± 2.31% | Vanilla OPSD | 42.28% | -1.41 | +3.66 | -0.19 | +0.69 | 1/3 |

## Gate survival and learning

Survival pools effective and sampled counts over the three seeds. Learn reports the diagonal mean ± sample SD. ΔLearn is relative to λ = 0.2 in percentage points. Time excludes evaluation.

| Stream | λ | Effective / sampled | Survival | Learn ± SD | ΔLearn | Mean training seconds |
|---|---:|---:|---:|---:|---:|---:|
| InstrDialog | 0.2 | 185 / 232 | 79.74% | 38.28% ± 1.12% | +0.00 | 478.8 |
| InstrDialog | 0.5 | 210 / 264 | 79.55% | 36.98% ± 2.04% | -1.30 | 488.0 |
| InstrDialog | 1.0 | 227 / 271 | 83.76% | 39.79% ± 1.42% | +1.51 | 496.8 |
| InstrDialog++ | 0.2 | 495 / 653 | 75.80% | 45.56% ± 0.73% | +0.00 | 1253.6 |
| InstrDialog++ | 0.5 | 478 / 636 | 75.16% | 45.14% ± 0.77% | -0.43 | 1245.9 |
| InstrDialog++ | 1.0 | 437 / 587 | 74.45% | 45.90% ± 0.27% | +0.33 | 1275.6 |

[Seed details](summary.json) · [Plan](../plan.json) · [All weights](../sensitivity.md)
