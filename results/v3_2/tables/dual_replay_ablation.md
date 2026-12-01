# Dual Replay Ablation

| Method | Stream | n | Status | Seen-Avg Acc | Seen-Avg Task-aware Acc | Forgetting | Task-aware Forgetting | Token F1 | ROUGE-L | BLEU | LCS Overlap | Current-Seg Acc | Current-Seg Task-aware Acc | Task-aware Score Mean | Historical Accuracy | Learning Accuracy | BWT |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dual_replay_degraded_only_ce_opsd | instrdialog | 3/3 | complete | 0.372 ± 0.022 | 0.377 ± 0.026 | 0.067 ± 0.010 | 0.063 ± 0.013 | 0.466 ± 0.021 | 0.461 ± 0.020 | 0.493 ± 0.018 | 0.455 ± 0.022 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.377 ± 0.026 | 0.393 ± 0.023 | 0.382 ± 0.003 | -0.011 ± 0.020 |
| dual_replay_degraded_only_ce_opsd | instrdialogpp | 3/3 | complete | 0.404 ± 0.031 | 0.408 ± 0.030 | 0.098 ± 0.022 | 0.098 ± 0.022 | 0.520 ± 0.023 | 0.513 ± 0.022 | 0.565 ± 0.019 | 0.510 ± 0.023 | 0.033 ± 0.058 | 0.033 ± 0.058 | 0.408 ± 0.030 | 0.414 ± 0.031 | 0.441 ± 0.013 | -0.038 ± 0.026 |
| dual_replay_full_matched_current_ce_opsd | instrdialog | 3/3 | complete | 0.367 ± 0.076 | 0.379 ± 0.073 | 0.093 ± 0.070 | 0.083 ± 0.063 | 0.483 ± 0.083 | 0.478 ± 0.083 | 0.503 ± 0.051 | 0.479 ± 0.085 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.379 ± 0.073 | 0.387 ± 0.080 | 0.393 ± 0.011 | -0.028 ± 0.091 |
| dual_replay_full_matched_current_ce_opsd | instrdialogpp | 2/3 | incomplete | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| dual_replay_related_only_ce_opsd | instrdialog | 3/3 | complete | 0.358 ± 0.014 | 0.374 ± 0.014 | 0.078 ± 0.028 | 0.070 ± 0.020 | 0.464 ± 0.005 | 0.459 ± 0.005 | 0.485 ± 0.013 | 0.457 ± 0.007 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.374 ± 0.014 | 0.378 ± 0.015 | 0.389 ± 0.014 | -0.033 ± 0.029 |
| dual_replay_related_only_ce_opsd | instrdialogpp | 3/3 | complete | 0.395 ± 0.044 | 0.398 ± 0.043 | 0.110 ± 0.030 | 0.107 ± 0.029 | 0.524 ± 0.037 | 0.516 ± 0.037 | 0.571 ± 0.023 | 0.513 ± 0.037 | 0.033 ± 0.058 | 0.033 ± 0.058 | 0.398 ± 0.043 | 0.405 ± 0.045 | 0.429 ± 0.007 | -0.035 ± 0.038 |
| random_matched_current_ce_opsd | instrdialog | 0/3 | incomplete | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| random_matched_current_ce_opsd | instrdialogpp | 0/3 | incomplete | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
