# Main Comparison 3Seed

| Method | Stream | n | Status | Seen-Avg Acc | Seen-Avg Task-aware Acc | Forgetting | Task-aware Forgetting | Token F1 | ROUGE-L | BLEU | LCS Overlap | Current-Seg Acc | Current-Seg Task-aware Acc | Task-aware Score Mean | Historical Accuracy | Learning Accuracy | BWT |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| compat_uniform_rho20_fixed56_ce_opsd | instrdialog | 3/3 | complete | 0.393 ± 0.018 | 0.402 ± 0.024 | 0.050 ± 0.024 | 0.048 ± 0.026 | 0.492 ± 0.027 | 0.487 ± 0.028 | 0.509 ± 0.015 | 0.482 ± 0.026 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.402 ± 0.024 | 0.415 ± 0.020 | 0.388 ± 0.030 | 0.006 ± 0.048 |
| compat_uniform_rho20_fixed56_ce_opsd | instrdialogpp | 2/3 | incomplete | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| pgdr_rho20_fixed56_ce_opsd | instrdialog | 3/3 | complete | 0.372 ± 0.067 | 0.377 ± 0.058 | 0.078 ± 0.069 | 0.074 ± 0.063 | 0.478 ± 0.066 | 0.473 ± 0.067 | 0.496 ± 0.044 | 0.468 ± 0.062 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.377 ± 0.058 | 0.393 ± 0.070 | 0.384 ± 0.014 | -0.013 ± 0.071 |
| pgdr_rho20_fixed56_ce_opsd | instrdialogpp | 3/3 | complete | 0.426 ± 0.011 | 0.426 ± 0.011 | 0.084 ± 0.008 | 0.087 ± 0.009 | 0.545 ± 0.006 | 0.538 ± 0.005 | 0.585 ± 0.002 | 0.531 ± 0.005 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.426 ± 0.011 | 0.438 ± 0.012 | 0.435 ± 0.018 | -0.009 ± 0.007 |
| random_rho20_fixed56_ce_opsd | instrdialog | 3/3 | complete | 0.335 ± 0.027 | 0.346 ± 0.021 | 0.111 ± 0.017 | 0.106 ± 0.010 | 0.450 ± 0.039 | 0.445 ± 0.038 | 0.474 ± 0.029 | 0.443 ± 0.037 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.346 ± 0.021 | 0.354 ± 0.029 | 0.382 ± 0.018 | -0.050 ± 0.019 |
| random_rho20_fixed56_ce_opsd | instrdialogpp | 3/3 | complete | 0.431 ± 0.011 | 0.434 ± 0.009 | 0.086 ± 0.010 | 0.085 ± 0.009 | 0.551 ± 0.006 | 0.542 ± 0.006 | 0.584 ± 0.011 | 0.541 ± 0.007 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.434 ± 0.009 | 0.442 ± 0.011 | 0.438 ± 0.008 | -0.007 ± 0.016 |
