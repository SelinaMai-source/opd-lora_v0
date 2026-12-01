# Replay Perturbation

| Method | Stream | n | Status | Seen-Avg Acc | Seen-Avg Task-aware Acc | Forgetting | Task-aware Forgetting | Token F1 | ROUGE-L | BLEU | LCS Overlap | Current-Seg Acc | Current-Seg Task-aware Acc | Task-aware Score Mean | Historical Accuracy | Learning Accuracy | BWT |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dual_replay_full_matched_current_ce_opsd | instrdialog | 1/3 | incomplete | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| dual_replay_full_matched_current_ce_opsd | instrdialogpp | 0/3 | incomplete | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| replay_perturbation_replace25_ce_opsd | instrdialog | 3/3 | complete | 0.379 ± 0.027 | 0.388 ± 0.026 | 0.085 ± 0.014 | 0.078 ± 0.015 | 0.485 ± 0.023 | 0.480 ± 0.025 | 0.499 ± 0.018 | 0.479 ± 0.022 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.388 ± 0.026 | 0.400 ± 0.029 | 0.388 ± 0.013 | -0.009 ± 0.017 |
| replay_perturbation_replace25_ce_opsd | instrdialogpp | 3/3 | complete | 0.420 ± 0.025 | 0.423 ± 0.029 | 0.098 ± 0.034 | 0.096 ± 0.038 | 0.547 ± 0.025 | 0.539 ± 0.024 | 0.578 ± 0.017 | 0.536 ± 0.030 | 0.100 ± 0.100 | 0.100 ± 0.100 | 0.423 ± 0.029 | 0.429 ± 0.025 | 0.454 ± 0.009 | -0.035 ± 0.016 |
| replay_perturbation_replace50_ce_opsd | instrdialog | 3/3 | complete | 0.375 ± 0.017 | 0.388 ± 0.021 | 0.070 ± 0.003 | 0.063 ± 0.013 | 0.481 ± 0.030 | 0.477 ± 0.029 | 0.497 ± 0.019 | 0.476 ± 0.033 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.388 ± 0.021 | 0.396 ± 0.018 | 0.407 ± 0.003 | -0.033 ± 0.019 |
| replay_perturbation_replace50_ce_opsd | instrdialogpp | 3/3 | complete | 0.417 ± 0.033 | 0.418 ± 0.034 | 0.095 ± 0.030 | 0.095 ± 0.030 | 0.539 ± 0.025 | 0.531 ± 0.025 | 0.576 ± 0.014 | 0.526 ± 0.025 | 0.067 ± 0.058 | 0.067 ± 0.058 | 0.418 ± 0.034 | 0.426 ± 0.036 | 0.449 ± 0.004 | -0.033 ± 0.032 |
