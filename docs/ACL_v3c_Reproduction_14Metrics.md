# v3c recovery and reproduction

The historical results were released to three decimals. Differences use those displayed values and full-precision recovered or reproduced measurements.

36 of 36 experimental conditions have validated records.

## Per-seed results

| Source run | Actual run | Status | Seen-Avg Acc | Seen-Avg Task-aware Acc | Forgetting | Task-aware Forgetting | Token F1 | ROUGE-L | BLEU | LCS Overlap | Current-Seg Acc | Current-Seg Task-aware Acc | Task-aware Score Mean | Historical Accuracy | Learning Accuracy | BWT |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v3c_R_ce_instrdialog_seed456 | v3c_repro_R_ce_instrdialog_seed456 | complete | 0.384 | 0.384 | 0.072 | 0.078 | 0.485 | 0.480 | 0.501 | 0.471 | 0.000 | 0.000 | 0.384 | 0.406 | 0.400 | -0.017 |
| v3c_U_ce_instrdialog_seed456 | v3c_repro_U_ce_instrdialog_seed456 | complete | 0.437 | 0.442 | 0.017 | 0.017 | 0.535 | 0.531 | 0.540 | 0.527 | 0.000 | 0.000 | 0.442 | 0.461 | 0.400 | 0.039 |
| v3c_P_ce_instrdialog_seed456 | v3c_repro_P_ce_instrdialog_seed456 | complete | 0.311 | 0.311 | 0.150 | 0.156 | 0.409 | 0.404 | 0.443 | 0.396 | 0.000 | 0.000 | 0.311 | 0.328 | 0.353 | -0.044 |
| v3c_R_opsd_instrdialog_seed456 | v3c_repro_R_opsd_instrdialog_seed456 | complete | 0.337 | 0.347 | 0.106 | 0.106 | 0.442 | 0.436 | 0.463 | 0.432 | 0.000 | 0.000 | 0.347 | 0.356 | 0.395 | -0.061 |
| v3c_U_opsd_instrdialog_seed456 | v3c_repro_U_opsd_instrdialog_seed456 | complete | 0.342 | 0.358 | 0.111 | 0.106 | 0.451 | 0.445 | 0.477 | 0.448 | 0.000 | 0.000 | 0.358 | 0.361 | 0.395 | -0.056 |
| v3c_P_opsd_instrdialog_seed456 | v3c_repro_P_opsd_instrdialog_seed456 | complete | 0.400 | 0.405 | 0.056 | 0.056 | 0.521 | 0.514 | 0.528 | 0.517 | 0.000 | 0.000 | 0.405 | 0.422 | 0.384 | 0.017 |
| v3c_R_ce_instrdialogpp_seed456 | v3c_repro_R_ce_instrdialogpp_seed456 | complete | 0.405 | 0.405 | 0.116 | 0.122 | 0.537 | 0.529 | 0.581 | 0.522 | 0.100 | 0.100 | 0.405 | 0.414 | 0.463 | -0.059 |
| v3c_U_ce_instrdialogpp_seed456 | v3c_repro_U_ce_instrdialogpp_seed456 | complete | 0.408 | 0.408 | 0.111 | 0.114 | 0.532 | 0.524 | 0.581 | 0.522 | 0.000 | 0.000 | 0.408 | 0.419 | 0.429 | -0.022 |
| v3c_P_ce_instrdialogpp_seed456 | v3c_repro_P_ce_instrdialogpp_seed456 | complete | 0.439 | 0.442 | 0.078 | 0.078 | 0.571 | 0.564 | 0.602 | 0.561 | 0.000 | 0.000 | 0.442 | 0.451 | 0.453 | -0.014 |
| v3c_R_opsd_instrdialogpp_seed456 | v3c_repro_R_opsd_instrdialogpp_seed456 | complete | 0.411 | 0.411 | 0.114 | 0.116 | 0.533 | 0.526 | 0.579 | 0.521 | 0.100 | 0.100 | 0.411 | 0.419 | 0.461 | -0.051 |
| v3c_U_opsd_instrdialogpp_seed456 | v3c_repro_U_opsd_instrdialogpp_seed456 | complete | 0.461 | 0.463 | 0.062 | 0.062 | 0.580 | 0.571 | 0.606 | 0.569 | 0.100 | 0.100 | 0.463 | 0.470 | 0.450 | 0.011 |
| v3c_P_opsd_instrdialogpp_seed456 | v3c_repro_P_opsd_instrdialogpp_seed456 | complete | 0.426 | 0.426 | 0.086 | 0.086 | 0.557 | 0.549 | 0.594 | 0.548 | 0.200 | 0.200 | 0.426 | 0.432 | 0.445 | -0.019 |
| v3c_R_ce_instrdialog_seed789 | v3c_repro_R_ce_instrdialog_seed789 | complete | 0.358 | 0.368 | 0.089 | 0.078 | 0.463 | 0.455 | 0.474 | 0.458 | 0.000 | 0.000 | 0.368 | 0.378 | 0.411 | -0.056 |
| v3c_R_ce_instrdialog_seed42 | v3c_repro_R_ce_instrdialog_seed42 | complete | 0.379 | 0.384 | 0.078 | 0.072 | 0.486 | 0.483 | 0.506 | 0.483 | 0.000 | 0.000 | 0.384 | 0.400 | 0.416 | -0.039 |
| v3c_P_ce_instrdialog_seed789 | v3c_repro_P_ce_instrdialog_seed789 | complete | 0.379 | 0.384 | 0.106 | 0.106 | 0.472 | 0.468 | 0.491 | 0.464 | 0.000 | 0.000 | 0.384 | 0.400 | 0.400 | -0.022 |
| v3c_P_ce_instrdialog_seed42 | v3c_repro_P_ce_instrdialog_seed42 | complete | 0.374 | 0.384 | 0.078 | 0.067 | 0.495 | 0.491 | 0.510 | 0.493 | 0.000 | 0.000 | 0.384 | 0.394 | 0.395 | -0.022 |
| v3c_R_opsd_instrdialog_seed789 | v3c_repro_R_opsd_instrdialog_seed789 | complete | 0.379 | 0.395 | 0.072 | 0.061 | 0.498 | 0.495 | 0.507 | 0.501 | 0.000 | 0.000 | 0.395 | 0.400 | 0.411 | -0.033 |
| v3c_R_opsd_instrdialog_seed42 | v3c_repro_R_opsd_instrdialog_seed42 | complete | 0.274 | 0.274 | 0.156 | 0.156 | 0.373 | 0.366 | 0.431 | 0.362 | 0.000 | 0.000 | 0.274 | 0.289 | 0.358 | -0.089 |
| v3c_P_opsd_instrdialog_seed789 | v3c_repro_P_opsd_instrdialog_seed789 | complete | 0.353 | 0.368 | 0.106 | 0.100 | 0.452 | 0.444 | 0.482 | 0.441 | 0.000 | 0.000 | 0.368 | 0.372 | 0.379 | -0.028 |
| v3c_P_opsd_instrdialog_seed42 | v3c_repro_P_opsd_instrdialog_seed42 | complete | 0.384 | 0.395 | 0.067 | 0.056 | 0.502 | 0.498 | 0.516 | 0.497 | 0.000 | 0.000 | 0.395 | 0.406 | 0.411 | -0.028 |
| v3c_R_ce_instrdialogpp_seed789 | v3c_repro_R_ce_instrdialogpp_seed789 | complete | 0.434 | 0.434 | 0.078 | 0.084 | 0.531 | 0.524 | 0.588 | 0.520 | 0.100 | 0.100 | 0.434 | 0.443 | 0.434 | -0.000 |
| v3c_R_ce_instrdialogpp_seed42 | v3c_repro_R_ce_instrdialogpp_seed42 | complete | 0.418 | 0.418 | 0.092 | 0.092 | 0.553 | 0.546 | 0.590 | 0.540 | 0.200 | 0.200 | 0.418 | 0.424 | 0.455 | -0.038 |
| v3c_P_ce_instrdialogpp_seed789 | v3c_repro_P_ce_instrdialogpp_seed789 | complete | 0.411 | 0.413 | 0.086 | 0.086 | 0.540 | 0.533 | 0.580 | 0.531 | 0.000 | 0.000 | 0.413 | 0.422 | 0.450 | -0.041 |
| v3c_P_ce_instrdialogpp_seed42 | v3c_repro_P_ce_instrdialogpp_seed42 | complete | 0.400 | 0.400 | 0.124 | 0.127 | 0.511 | 0.505 | 0.563 | 0.499 | 0.100 | 0.100 | 0.400 | 0.408 | 0.437 | -0.038 |
| v3c_R_opsd_instrdialogpp_seed789 | v3c_repro_R_opsd_instrdialogpp_seed789 | complete | 0.368 | 0.382 | 0.143 | 0.132 | 0.507 | 0.499 | 0.552 | 0.499 | 0.000 | 0.000 | 0.382 | 0.378 | 0.447 | -0.081 |
| v3c_R_opsd_instrdialogpp_seed42 | v3c_repro_R_opsd_instrdialogpp_seed42 | complete | 0.392 | 0.395 | 0.127 | 0.124 | 0.523 | 0.514 | 0.569 | 0.512 | 0.200 | 0.200 | 0.395 | 0.397 | 0.429 | -0.038 |
| v3c_P_opsd_instrdialogpp_seed789 | v3c_repro_P_opsd_instrdialogpp_seed789 | complete | 0.424 | 0.426 | 0.081 | 0.081 | 0.551 | 0.542 | 0.584 | 0.537 | 0.100 | 0.100 | 0.426 | 0.432 | 0.445 | -0.022 |
| v3c_P_opsd_instrdialogpp_seed42 | v3c_repro_P_opsd_instrdialogpp_seed42 | complete | 0.424 | 0.426 | 0.095 | 0.092 | 0.551 | 0.545 | 0.585 | 0.540 | 0.000 | 0.000 | 0.426 | 0.435 | 0.458 | -0.035 |
| v3c_U_ce_instrdialog_seed789 | v3c_repro_U_ce_instrdialog_seed789 | complete | 0.368 | 0.374 | 0.117 | 0.111 | 0.479 | 0.475 | 0.488 | 0.471 | 0.000 | 0.000 | 0.374 | 0.389 | 0.405 | -0.039 |
| v3c_U_ce_instrdialog_seed42 | v3c_repro_U_ce_instrdialog_seed42 | complete | 0.389 | 0.405 | 0.072 | 0.056 | 0.507 | 0.500 | 0.512 | 0.500 | 0.000 | 0.000 | 0.405 | 0.411 | 0.368 | 0.022 |
| v3c_U_opsd_instrdialog_seed789 | v3c_repro_U_opsd_instrdialog_seed789 | complete | 0.379 | 0.395 | 0.078 | 0.067 | 0.492 | 0.487 | 0.505 | 0.491 | 0.000 | 0.000 | 0.395 | 0.400 | 0.379 | 0.000 |
| v3c_U_opsd_instrdialog_seed42 | v3c_repro_U_opsd_instrdialog_seed42 | complete | 0.405 | 0.416 | 0.044 | 0.039 | 0.520 | 0.513 | 0.522 | 0.512 | 0.000 | 0.000 | 0.416 | 0.428 | 0.395 | 0.011 |
| v3c_U_ce_instrdialogpp_seed789 | v3c_repro_U_ce_instrdialogpp_seed789 | complete | 0.458 | 0.463 | 0.054 | 0.051 | 0.576 | 0.568 | 0.600 | 0.566 | 0.000 | 0.000 | 0.463 | 0.470 | 0.434 | 0.024 |
| v3c_U_ce_instrdialogpp_seed42 | v3c_repro_U_ce_instrdialogpp_seed42 | complete | 0.429 | 0.432 | 0.078 | 0.076 | 0.553 | 0.545 | 0.587 | 0.540 | 0.100 | 0.100 | 0.432 | 0.438 | 0.424 | 0.005 |
| v3c_U_opsd_instrdialogpp_seed789 | v3c_repro_U_opsd_instrdialogpp_seed789 | complete | 0.434 | 0.437 | 0.068 | 0.065 | 0.555 | 0.549 | 0.583 | 0.544 | 0.000 | 0.000 | 0.437 | 0.446 | 0.453 | -0.019 |
| v3c_U_opsd_instrdialogpp_seed42 | v3c_repro_U_opsd_instrdialogpp_seed42 | complete | 0.439 | 0.439 | 0.062 | 0.062 | 0.568 | 0.560 | 0.592 | 0.554 | 0.100 | 0.100 | 0.439 | 0.449 | 0.429 | 0.011 |

## Three-seed results

| Method | Stream | n | Status | Seen-Avg Acc | Seen-Avg Task-aware Acc | Forgetting | Task-aware Forgetting | Token F1 | ROUGE-L | BLEU | LCS Overlap | Current-Seg Acc | Current-Seg Task-aware Acc | Task-aware Score Mean | Historical Accuracy | Learning Accuracy | BWT |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v3c_P_ce | instrdialog | 3/3 | complete | 0.354 ± 0.038 | 0.360 ± 0.043 | 0.111 ± 0.036 | 0.109 ± 0.045 | 0.459 ± 0.044 | 0.454 ± 0.045 | 0.481 ± 0.035 | 0.451 ± 0.050 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.360 ± 0.043 | 0.374 ± 0.040 | 0.382 ± 0.026 | -0.030 ± 0.013 |
| v3c_P_ce | instrdialogpp | 3/3 | complete | 0.417 ± 0.020 | 0.418 ± 0.022 | 0.096 ± 0.025 | 0.097 ± 0.026 | 0.541 ± 0.030 | 0.534 ± 0.030 | 0.582 ± 0.020 | 0.530 ± 0.031 | 0.033 ± 0.058 | 0.033 ± 0.058 | 0.418 ± 0.022 | 0.427 ± 0.022 | 0.446 ± 0.008 | -0.031 ± 0.015 |
| v3c_P_opsd | instrdialog | 3/3 | complete | 0.379 ± 0.024 | 0.389 ± 0.019 | 0.076 ± 0.026 | 0.070 ± 0.026 | 0.491 ± 0.036 | 0.485 ± 0.037 | 0.509 ± 0.024 | 0.485 ± 0.039 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.389 ± 0.019 | 0.400 ± 0.025 | 0.391 ± 0.017 | -0.013 ± 0.026 |
| v3c_P_opsd | instrdialogpp | 3/3 | complete | 0.425 ± 0.002 | 0.426 ± 0.000 | 0.087 ± 0.007 | 0.086 ± 0.005 | 0.553 ± 0.003 | 0.545 ± 0.003 | 0.588 ± 0.006 | 0.542 ± 0.006 | 0.100 ± 0.100 | 0.100 ± 0.100 | 0.426 ± 0.000 | 0.433 ± 0.002 | 0.449 ± 0.008 | -0.025 ± 0.009 |
| v3c_R_ce | instrdialog | 3/3 | complete | 0.374 ± 0.014 | 0.379 ± 0.009 | 0.080 ± 0.008 | 0.076 ± 0.003 | 0.478 ± 0.013 | 0.473 ± 0.015 | 0.494 ± 0.017 | 0.471 ± 0.012 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.379 ± 0.009 | 0.394 ± 0.015 | 0.409 ± 0.008 | -0.037 ± 0.020 |
| v3c_R_ce | instrdialogpp | 3/3 | complete | 0.419 ± 0.014 | 0.419 ± 0.014 | 0.095 ± 0.019 | 0.099 ± 0.020 | 0.540 ± 0.011 | 0.533 ± 0.011 | 0.586 ± 0.005 | 0.527 ± 0.011 | 0.133 ± 0.058 | 0.133 ± 0.058 | 0.419 ± 0.014 | 0.427 ± 0.015 | 0.451 ± 0.015 | -0.032 ± 0.030 |
| v3c_R_opsd | instrdialog | 3/3 | complete | 0.330 ± 0.053 | 0.339 ± 0.061 | 0.111 ± 0.042 | 0.107 ± 0.047 | 0.438 ± 0.063 | 0.432 ± 0.065 | 0.467 ± 0.038 | 0.432 ± 0.069 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.339 ± 0.061 | 0.348 ± 0.056 | 0.388 ± 0.027 | -0.061 ± 0.028 |
| v3c_R_opsd | instrdialogpp | 3/3 | complete | 0.390 ± 0.021 | 0.396 ± 0.014 | 0.128 ± 0.015 | 0.124 ± 0.008 | 0.521 ± 0.013 | 0.513 ± 0.014 | 0.567 ± 0.014 | 0.511 ± 0.011 | 0.100 ± 0.100 | 0.100 ± 0.100 | 0.396 ± 0.014 | 0.398 ± 0.020 | 0.446 ± 0.016 | -0.057 ± 0.022 |
| v3c_U_ce | instrdialog | 3/3 | complete | 0.398 ± 0.035 | 0.407 ± 0.034 | 0.069 ± 0.050 | 0.061 ± 0.047 | 0.507 ± 0.028 | 0.502 ± 0.028 | 0.514 ± 0.026 | 0.499 ± 0.028 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.407 ± 0.034 | 0.420 ± 0.037 | 0.391 ± 0.020 | 0.007 ± 0.041 |
| v3c_U_ce | instrdialogpp | 3/3 | complete | 0.432 ± 0.025 | 0.434 ± 0.028 | 0.081 ± 0.028 | 0.080 ± 0.031 | 0.554 ± 0.022 | 0.545 ± 0.022 | 0.589 ± 0.010 | 0.543 ± 0.022 | 0.033 ± 0.058 | 0.033 ± 0.058 | 0.434 ± 0.028 | 0.442 ± 0.026 | 0.429 ± 0.005 | 0.003 ± 0.023 |
| v3c_U_opsd | instrdialog | 3/3 | complete | 0.375 ± 0.032 | 0.389 ± 0.029 | 0.078 ± 0.033 | 0.070 ± 0.033 | 0.488 ± 0.035 | 0.482 ± 0.034 | 0.501 ± 0.023 | 0.484 ± 0.032 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.389 ± 0.029 | 0.396 ± 0.033 | 0.389 ± 0.009 | -0.015 ± 0.036 |
| v3c_U_opsd | instrdialogpp | 3/3 | complete | 0.445 ± 0.014 | 0.446 ± 0.014 | 0.064 ± 0.003 | 0.063 ± 0.002 | 0.568 ± 0.013 | 0.560 ± 0.011 | 0.594 ± 0.011 | 0.556 ± 0.012 | 0.067 ± 0.058 | 0.067 ± 0.058 | 0.446 ± 0.014 | 0.455 ± 0.013 | 0.444 ± 0.013 | 0.001 ± 0.017 |

## Comparison with historical values

| Original run | Actual run | Old Acc | Measured Acc | Δ Acc | Old Forgetting | Measured Forgetting | Δ Forgetting | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v3c_R_ce_instrdialog_seed456 | v3c_repro_R_ce_instrdialog_seed456 | 0.379 | 0.384 | 0.005 | 0.067 | 0.072 | 0.005 | complete |
| v3c_U_ce_instrdialog_seed456 | v3c_repro_U_ce_instrdialog_seed456 | 0.379 | 0.437 | 0.058 | 0.089 | 0.017 | -0.072 | complete |
| v3c_P_ce_instrdialog_seed456 | v3c_repro_P_ce_instrdialog_seed456 | 0.395 | 0.311 | -0.084 | 0.033 | 0.150 | 0.117 | complete |
| v3c_R_opsd_instrdialog_seed456 | v3c_repro_R_opsd_instrdialog_seed456 | 0.426 | 0.337 | -0.089 | 0.028 | 0.106 | 0.078 | complete |
| v3c_U_opsd_instrdialog_seed456 | v3c_repro_U_opsd_instrdialog_seed456 | 0.395 | 0.342 | -0.053 | 0.061 | 0.111 | 0.050 | complete |
| v3c_P_opsd_instrdialog_seed456 | v3c_repro_P_opsd_instrdialog_seed456 | 0.374 | 0.400 | 0.026 | 0.083 | 0.056 | -0.027 | complete |
| v3c_R_ce_instrdialogpp_seed456 | v3c_repro_R_ce_instrdialogpp_seed456 | 0.434 | 0.405 | -0.029 | 0.100 | 0.116 | 0.016 | complete |
| v3c_U_ce_instrdialogpp_seed456 | v3c_repro_U_ce_instrdialogpp_seed456 | 0.403 | 0.408 | 0.005 | 0.105 | 0.111 | 0.006 | complete |
| v3c_P_ce_instrdialogpp_seed456 | v3c_repro_P_ce_instrdialogpp_seed456 | 0.400 | 0.439 | 0.039 | 0.103 | 0.078 | -0.025 | complete |
| v3c_R_opsd_instrdialogpp_seed456 | v3c_repro_R_opsd_instrdialogpp_seed456 | 0.442 | 0.411 | -0.031 | 0.068 | 0.114 | 0.046 | complete |
| v3c_U_opsd_instrdialogpp_seed456 | v3c_repro_U_opsd_instrdialogpp_seed456 | 0.403 | 0.461 | 0.058 | 0.116 | 0.062 | -0.054 | complete |
| v3c_P_opsd_instrdialogpp_seed456 | v3c_repro_P_opsd_instrdialogpp_seed456 | 0.416 | 0.426 | 0.010 | 0.105 | 0.086 | -0.019 | complete |
| v3c_R_ce_instrdialog_seed789 | v3c_repro_R_ce_instrdialog_seed789 | 0.411 | 0.358 | -0.053 | 0.050 | 0.089 | 0.039 | complete |
| v3c_R_ce_instrdialog_seed42 | v3c_repro_R_ce_instrdialog_seed42 | 0.316 | 0.379 | 0.063 | 0.144 | 0.078 | -0.066 | complete |
| v3c_P_ce_instrdialog_seed789 | v3c_repro_P_ce_instrdialog_seed789 | 0.374 | 0.379 | 0.005 | 0.106 | 0.106 | -0.000 | complete |
| v3c_P_ce_instrdialog_seed42 | v3c_repro_P_ce_instrdialog_seed42 | 0.353 | 0.374 | 0.021 | 0.100 | 0.078 | -0.022 | complete |
| v3c_R_opsd_instrdialog_seed789 | v3c_repro_R_opsd_instrdialog_seed789 | 0.368 | 0.379 | 0.011 | 0.061 | 0.072 | 0.011 | complete |
| v3c_R_opsd_instrdialog_seed42 | v3c_repro_R_opsd_instrdialog_seed42 | 0.353 | 0.274 | -0.079 | 0.089 | 0.156 | 0.067 | complete |
| v3c_P_opsd_instrdialog_seed789 | v3c_repro_P_opsd_instrdialog_seed789 | 0.395 | 0.353 | -0.042 | 0.056 | 0.106 | 0.050 | complete |
| v3c_P_opsd_instrdialog_seed42 | v3c_repro_P_opsd_instrdialog_seed42 | 0.395 | 0.384 | -0.011 | 0.044 | 0.067 | 0.023 | complete |
| v3c_R_ce_instrdialogpp_seed789 | v3c_repro_R_ce_instrdialogpp_seed789 | 0.421 | 0.434 | 0.013 | 0.095 | 0.078 | -0.017 | complete |
| v3c_R_ce_instrdialogpp_seed42 | v3c_repro_R_ce_instrdialogpp_seed42 | 0.432 | 0.418 | -0.014 | 0.078 | 0.092 | 0.014 | complete |
| v3c_P_ce_instrdialogpp_seed789 | v3c_repro_P_ce_instrdialogpp_seed789 | 0.408 | 0.411 | 0.003 | 0.097 | 0.086 | -0.011 | complete |
| v3c_P_ce_instrdialogpp_seed42 | v3c_repro_P_ce_instrdialogpp_seed42 | 0.411 | 0.400 | -0.011 | 0.105 | 0.124 | 0.019 | complete |
| v3c_R_opsd_instrdialogpp_seed789 | v3c_repro_R_opsd_instrdialogpp_seed789 | 0.429 | 0.368 | -0.061 | 0.086 | 0.143 | 0.057 | complete |
| v3c_R_opsd_instrdialogpp_seed42 | v3c_repro_R_opsd_instrdialogpp_seed42 | 0.413 | 0.392 | -0.021 | 0.100 | 0.127 | 0.027 | complete |
| v3c_P_opsd_instrdialogpp_seed789 | v3c_repro_P_opsd_instrdialogpp_seed789 | 0.403 | 0.424 | 0.021 | 0.116 | 0.081 | -0.035 | complete |
| v3c_P_opsd_instrdialogpp_seed42 | v3c_repro_P_opsd_instrdialogpp_seed42 | 0.405 | 0.424 | 0.019 | 0.105 | 0.095 | -0.010 | complete |
| v3c_U_ce_instrdialog_seed789 | v3c_repro_U_ce_instrdialog_seed789 | 0.389 | 0.368 | -0.021 | 0.061 | 0.117 | 0.056 | complete |
| v3c_U_ce_instrdialog_seed42 | v3c_repro_U_ce_instrdialog_seed42 | 0.374 | 0.389 | 0.015 | 0.072 | 0.072 | 0.000 | complete |
| v3c_U_opsd_instrdialog_seed789 | v3c_repro_U_opsd_instrdialog_seed789 | 0.426 | 0.379 | -0.047 | 0.044 | 0.078 | 0.034 | complete |
| v3c_U_opsd_instrdialog_seed42 | v3c_repro_U_opsd_instrdialog_seed42 | 0.347 | 0.405 | 0.058 | 0.056 | 0.044 | -0.012 | complete |
| v3c_U_ce_instrdialogpp_seed789 | v3c_repro_U_ce_instrdialogpp_seed789 | 0.418 | 0.458 | 0.040 | 0.097 | 0.054 | -0.043 | complete |
| v3c_U_ce_instrdialogpp_seed42 | v3c_repro_U_ce_instrdialogpp_seed42 | 0.421 | 0.429 | 0.008 | 0.116 | 0.078 | -0.038 | complete |
| v3c_U_opsd_instrdialogpp_seed789 | v3c_repro_U_opsd_instrdialogpp_seed789 | 0.439 | 0.434 | -0.005 | 0.089 | 0.068 | -0.021 | complete |
| v3c_U_opsd_instrdialogpp_seed42 | v3c_repro_U_opsd_instrdialogpp_seed42 | 0.405 | 0.439 | 0.034 | 0.116 | 0.062 | -0.054 | complete |

## Paired effects within the same protocol

| Contrast | Benchmark | n | Accuracy Δ | Forgetting Δ | Historical Accuracy Δ | Learning Accuracy Δ | BWT Δ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| pgdr_minus_random_ce | instrdialog | 3 | -0.019 | 0.031 | -0.020 | -0.026 | 0.007 |
| pgdr_minus_random_ce | instrdialogpp | 3 | -0.003 | 0.001 | 0.000 | -0.004 | 0.002 |
| pgdr_minus_random_opsd | instrdialog | 3 | 0.049 | -0.035 | 0.052 | 0.004 | 0.048 |
| pgdr_minus_random_opsd | instrdialogpp | 3 | 0.034 | -0.041 | 0.035 | 0.004 | 0.032 |
| pgdr_minus_compat_opsd | instrdialog | 3 | 0.004 | -0.002 | 0.004 | 0.002 | 0.002 |
| pgdr_minus_compat_opsd | instrdialogpp | 3 | -0.020 | 0.023 | -0.022 | 0.005 | -0.026 |
| pgdr_minus_compat_ce | instrdialog | 3 | -0.044 | 0.043 | -0.046 | -0.009 | -0.037 |
| pgdr_minus_compat_ce | instrdialogpp | 3 | -0.015 | 0.015 | -0.015 | 0.018 | -0.033 |
| factorial_interaction | instrdialog | 3 | 0.068 | -0.067 | 0.072 | 0.030 | 0.041 |
| factorial_interaction | instrdialogpp | 3 | 0.037 | -0.041 | 0.035 | 0.008 | 0.030 |
| R_opsd_effect | instrdialog | 3 | -0.044 | 0.031 | -0.046 | -0.021 | -0.024 |
| R_opsd_effect | instrdialogpp | 3 | -0.029 | 0.032 | -0.029 | -0.005 | -0.024 |
| U_opsd_effect | instrdialog | 3 | -0.023 | 0.009 | -0.024 | -0.002 | -0.022 |
| U_opsd_effect | instrdialogpp | 3 | 0.013 | -0.017 | 0.013 | 0.015 | -0.002 |
| P_opsd_effect | instrdialog | 3 | 0.025 | -0.035 | 0.026 | 0.009 | 0.017 |
| P_opsd_effect | instrdialogpp | 3 | 0.008 | -0.009 | 0.006 | 0.003 | 0.005 |
