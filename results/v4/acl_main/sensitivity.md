# Sensitivity to the replay-only OPSD weight

The [monitor decision](calibration/calibration_review.json) fixed [λ = 0.2](lambda_decision.json) before comparing the formal evaluation of all three settings. Six Stage 1 runs supply λ = 0.2. Each other setting has six runs.

Llama 3.1 8B Instruct, Order A. Entries are means ± sample SD over seeds 456, 789 and 42. Acc, Hist, Learn and BWT are task macro averages. Time excludes formal evaluation. Rollouts count sampled training sequences.

## InstrDialog

| λ | Acc ↑ | Hist ↑ | Learn ↑ | BWT ↑ | Time ↓ | Rollouts ↓ |
|---:|---:|---:|---:|---:|---:|---:|
| 0.2 | 0.3744 ± 0.0192 | 0.3948 ± 0.0198 | 0.3828 ± 0.0112 | -0.0089 ± 0.0179 | 478.8 ± 13.0 | 77.3 ± 7.2 |
| 0.5 | 0.3765 ± 0.0068 | 0.3970 ± 0.0067 | 0.3698 ± 0.0204 | 0.0070 ± 0.0251 | 488.0 ± 9.8 | 88.0 ± 4.4 |
| 1.0 | 0.3681 ± 0.0226 | 0.3878 ± 0.0251 | 0.3979 ± 0.0142 | -0.0315 ± 0.0325 | 496.8 ± 6.4 | 90.3 ± 1.2 |

| λ | Diagonal drop ↓ | Token F1 ↑ | ROUGE-L ↑ | Task-Aware Acc ↑ | Peak GiB ↓ |
|---:|---:|---:|---:|---:|---:|
| 0.2 | 0.0363 ± 0.0216 | 0.4623 ± 0.0326 | 0.4591 ± 0.0322 | 0.3765 ± 0.0185 | 16.9908 ± 0.0000 |
| 0.5 | 0.0296 ± 0.0045 | 0.4654 ± 0.0117 | 0.4619 ± 0.0123 | 0.3786 ± 0.0063 | 16.9908 ± 0.0000 |
| 1.0 | 0.0437 ± 0.0251 | 0.4591 ± 0.0282 | 0.4556 ± 0.0285 | 0.3691 ± 0.0231 | 16.9908 ± 0.0000 |

| λ | Acc 456 | Acc 789 | Acc 42 | vs. U+CE | vs. SDDR+CE | vs. Vanilla OPSD |
|---:|---:|---:|---:|---:|---:|---:|
| 0.2 | 0.3537 | 0.3779 | 0.3916 | +0.67 (2/3) | +0.84 (2/3) | -0.98 (2/3) |
| 0.5 | 0.3695 | 0.3768 | 0.3832 | +0.88 (2/3) | +1.05 (3/3) | -0.77 (2/3) |
| 1.0 | 0.3737 | 0.3874 | 0.3432 | +0.04 (1/3) | +0.21 (2/3) | -1.61 (1/3) |

## InstrDialog++

| λ | Acc ↑ | Hist ↑ | Learn ↑ | BWT ↑ | Time ↓ | Rollouts ↓ |
|---:|---:|---:|---:|---:|---:|---:|
| 0.2 | 0.4297 ± 0.0231 | 0.4406 ± 0.0237 | 0.4556 ± 0.0073 | -0.0266 ± 0.0163 | 1253.6 ± 25.9 | 217.7 ± 10.7 |
| 0.5 | 0.4379 ± 0.0049 | 0.4478 ± 0.0053 | 0.4514 ± 0.0077 | -0.0138 ± 0.0129 | 1245.9 ± 15.7 | 212.0 ± 10.8 |
| 1.0 | 0.4404 ± 0.0102 | 0.4514 ± 0.0101 | 0.4590 ± 0.0027 | -0.0191 ± 0.0121 | 1275.6 ± 41.7 | 195.7 ± 12.2 |

| λ | Diagonal drop ↓ | Token F1 ↑ | ROUGE-L ↑ | Task-Aware Acc ↑ | Peak GiB ↓ |
|---:|---:|---:|---:|---:|---:|
| 0.2 | 0.0416 ± 0.0143 | 0.5388 ± 0.0210 | 0.5321 ± 0.0204 | 0.4330 ± 0.0216 | 20.0668 ± 0.0000 |
| 0.5 | 0.0362 ± 0.0106 | 0.5504 ± 0.0067 | 0.5438 ± 0.0065 | 0.4404 ± 0.0055 | 20.0668 ± 0.0000 |
| 1.0 | 0.0410 ± 0.0084 | 0.5552 ± 0.0092 | 0.5484 ± 0.0091 | 0.4443 ± 0.0107 | 20.0584 ± 0.0147 |

| λ | Acc 456 | Acc 789 | Acc 42 | vs. U+CE | vs. SDDR+CE | vs. Vanilla OPSD |
|---:|---:|---:|---:|---:|---:|---:|
| 0.2 | 0.4087 | 0.4544 | 0.4260 | +0.25 (1/3) | +0.18 (1/3) | +0.69 (1/3) |
| 0.5 | 0.4328 | 0.4384 | 0.4426 | +1.07 (3/3) | +1.01 (2/3) | +1.51 (3/3) |
| 1.0 | 0.4295 | 0.4421 | 0.4497 | +1.33 (3/3) | +1.26 (2/3) | +1.76 (3/3) |

Paired accuracy differences are in percentage points. Parentheses give the number of seed wins. Each setting uses three seeds.

λ = 0.5 improves final Acc over 0.2 on both streams while decreasing Learn. λ = 1.0 gives the highest Acc on InstrDialog++ and the lowest on InstrDialog. The locked λ is retained across the main comparisons.

[Seed metrics](sensitivity.json) · [Calibration](calibration/README.md) · [Protocol](../../../docs/protocol.md)
