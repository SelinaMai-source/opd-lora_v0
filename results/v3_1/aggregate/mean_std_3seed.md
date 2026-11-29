# Three-seed main results

| Method | Stream | n | Status | Seen-Avg Acc | Seen-Avg Task-aware Acc | Forgetting | Task-aware Forgetting | Token F1 | ROUGE-L | BLEU | LCS Overlap | Current-Seg Acc | Current-Seg Task-aware Acc | Task-aware Score Mean | Historical Accuracy | Learning Accuracy | BWT |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| no_replay_rho00_fixed56_ce_opsd | instrdialog | 0/3 | incomplete | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| no_replay_rho00_fixed56_ce_opsd | instrdialogpp | 0/3 | incomplete | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| pgdr_rho10_fixed56_ce_opsd | instrdialog | 0/3 | incomplete | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| pgdr_rho10_fixed56_ce_opsd | instrdialogpp | 0/3 | incomplete | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| pgdr_rho20_fixed56_ce_opsd | instrdialog | 0/3 | incomplete | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| pgdr_rho20_fixed56_ce_opsd | instrdialogpp | 0/3 | incomplete | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| pgdr_rho40_fixed56_ce_opsd | instrdialog | 0/3 | incomplete | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| pgdr_rho40_fixed56_ce_opsd | instrdialogpp | 0/3 | incomplete | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| random_rho10_fixed56_ce_opsd | instrdialog | 0/3 | incomplete | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| random_rho10_fixed56_ce_opsd | instrdialogpp | 0/3 | incomplete | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| random_rho20_fixed56_ce_opsd | instrdialog | 0/3 | incomplete | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| random_rho20_fixed56_ce_opsd | instrdialogpp | 0/3 | incomplete | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| random_rho40_fixed56_ce_opsd | instrdialog | 0/3 | incomplete | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| random_rho40_fixed56_ce_opsd | instrdialogpp | 0/3 | incomplete | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| dual_replay_degraded_only_ce_opsd | instrdialog | 3/3 | complete | 0.372 ± 0.022 | 0.377 ± 0.026 | 0.067 ± 0.010 | 0.063 ± 0.013 | 0.466 ± 0.021 | 0.461 ± 0.020 | 0.493 ± 0.018 | 0.455 ± 0.022 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.377 ± 0.026 | 0.393 ± 0.023 | 0.382 ± 0.003 | -0.011 ± 0.020 |
| dual_replay_degraded_only_ce_opsd | instrdialogpp | 3/3 | complete | 0.404 ± 0.031 | 0.408 ± 0.030 | 0.098 ± 0.022 | 0.098 ± 0.022 | 0.520 ± 0.023 | 0.513 ± 0.022 | 0.565 ± 0.019 | 0.510 ± 0.023 | 0.033 ± 0.058 | 0.033 ± 0.058 | 0.408 ± 0.030 | 0.414 ± 0.031 | 0.441 ± 0.013 | -0.038 ± 0.026 |
| dual_replay_related_only_ce_opsd | instrdialog | 3/3 | complete | 0.358 ± 0.014 | 0.374 ± 0.014 | 0.078 ± 0.028 | 0.070 ± 0.020 | 0.464 ± 0.005 | 0.459 ± 0.005 | 0.485 ± 0.013 | 0.457 ± 0.007 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.374 ± 0.014 | 0.378 ± 0.015 | 0.389 ± 0.014 | -0.033 ± 0.029 |
| dual_replay_related_only_ce_opsd | instrdialogpp | 3/3 | complete | 0.395 ± 0.044 | 0.398 ± 0.043 | 0.110 ± 0.030 | 0.107 ± 0.029 | 0.524 ± 0.037 | 0.516 ± 0.037 | 0.571 ± 0.023 | 0.513 ± 0.037 | 0.033 ± 0.058 | 0.033 ± 0.058 | 0.398 ± 0.043 | 0.405 ± 0.045 | 0.429 ± 0.007 | -0.035 ± 0.038 |
| inscl_reference_local_tags_matched_memory | instrdialog | 3/3 | complete | 0.375 ± 0.011 | 0.384 ± 0.011 | 0.087 ± 0.025 | 0.087 ± 0.025 | 0.492 ± 0.012 | 0.486 ± 0.012 | 0.501 ± 0.011 | 0.482 ± 0.015 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.384 ± 0.011 | 0.396 ± 0.012 | 0.379 ± 0.032 | -0.004 ± 0.039 |
| inscl_reference_local_tags_matched_memory | instrdialogpp | 0/3 | incomplete | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| no_replay_ce | instrdialog | 3/3 | complete | 0.304 ± 0.037 | 0.307 ± 0.032 | 0.139 ± 0.035 | 0.139 ± 0.034 | 0.389 ± 0.029 | 0.385 ± 0.031 | 0.429 ± 0.019 | 0.379 ± 0.030 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.307 ± 0.032 | 0.320 ± 0.039 | 0.400 ± 0.011 | -0.102 ± 0.036 |
| no_replay_ce | instrdialogpp | 3/3 | complete | 0.347 ± 0.045 | 0.351 ± 0.047 | 0.150 ± 0.049 | 0.149 ± 0.050 | 0.452 ± 0.052 | 0.445 ± 0.053 | 0.519 ± 0.037 | 0.446 ± 0.050 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.351 ± 0.047 | 0.357 ± 0.046 | 0.437 ± 0.021 | -0.092 ± 0.048 |
| no_replay_ce_opsd | instrdialog | 3/3 | complete | 0.307 ± 0.075 | 0.311 ± 0.074 | 0.131 ± 0.061 | 0.128 ± 0.060 | 0.402 ± 0.072 | 0.397 ± 0.072 | 0.430 ± 0.048 | 0.389 ± 0.077 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.311 ± 0.074 | 0.324 ± 0.079 | 0.374 ± 0.021 | -0.070 ± 0.059 |
| no_replay_ce_opsd | instrdialogpp | 3/3 | complete | 0.392 ± 0.019 | 0.395 ± 0.018 | 0.121 ± 0.007 | 0.121 ± 0.006 | 0.505 ± 0.018 | 0.498 ± 0.018 | 0.555 ± 0.006 | 0.496 ± 0.018 | 0.033 ± 0.058 | 0.033 ± 0.058 | 0.395 ± 0.018 | 0.402 ± 0.021 | 0.457 ± 0.016 | -0.067 ± 0.031 |
| replay_perturbation_replace25_ce_opsd | instrdialog | 0/3 | incomplete | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| replay_perturbation_replace25_ce_opsd | instrdialogpp | 0/3 | incomplete | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| replay_perturbation_replace50_ce_opsd | instrdialog | 0/3 | incomplete | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| replay_perturbation_replace50_ce_opsd | instrdialogpp | 0/3 | incomplete | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| sdft_reference_ema_adapter_forward_kl | instrdialog | 3/3 | complete | 0.000 ± 0.000 | 0.004 ± 0.006 | 0.002 ± 0.003 | 0.006 ± 0.010 | 0.053 ± 0.006 | 0.045 ± 0.005 | 0.052 ± 0.001 | 0.142 ± 0.021 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.004 ± 0.006 | 0.000 ± 0.000 | 0.002 ± 0.003 | -0.002 ± 0.003 |
| sdft_reference_ema_adapter_forward_kl | instrdialogpp | 3/3 | complete | 0.000 ± 0.000 | 0.026 ± 0.022 | 0.000 ± 0.000 | 0.060 ± 0.059 | 0.071 ± 0.021 | 0.063 ± 0.020 | 0.078 ± 0.014 | 0.183 ± 0.065 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.026 ± 0.022 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| v3c_P_ce | instrdialog | 0/3 | incomplete | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| v3c_P_ce | instrdialogpp | 0/3 | incomplete | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| v3c_P_opsd | instrdialog | 0/3 | incomplete | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| v3c_P_opsd | instrdialogpp | 0/3 | incomplete | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| v3c_R_ce | instrdialog | 0/3 | incomplete | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| v3c_R_ce | instrdialogpp | 0/3 | incomplete | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| v3c_R_opsd | instrdialog | 0/3 | incomplete | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| v3c_R_opsd | instrdialogpp | 0/3 | incomplete | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| v3c_U_ce | instrdialog | 0/3 | incomplete | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| v3c_U_ce | instrdialogpp | 0/3 | incomplete | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| v3c_U_opsd | instrdialog | 0/3 | incomplete | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| v3c_U_opsd | instrdialogpp | 0/3 | incomplete | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
