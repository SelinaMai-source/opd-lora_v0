# Baseline Validation

| Method | Stream | n | Status | Seen-Avg Acc | Seen-Avg Task-aware Acc | Forgetting | Task-aware Forgetting | Token F1 | ROUGE-L | BLEU | LCS Overlap | Current-Seg Acc | Current-Seg Task-aware Acc | Task-aware Score Mean | Historical Accuracy | Learning Accuracy | BWT |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| inscl_intent_json_matched_memory | instrdialog | 3/3 | complete | 0.381 ± 0.026 | 0.389 ± 0.023 | 0.069 ± 0.033 | 0.063 ± 0.029 | 0.494 ± 0.039 | 0.489 ± 0.039 | 0.508 ± 0.024 | 0.483 ± 0.037 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.389 ± 0.023 | 0.402 ± 0.028 | 0.372 ± 0.024 | 0.009 ± 0.017 |
| inscl_intent_json_matched_memory | instrdialogpp | 3/3 | complete | 0.411 ± 0.011 | 0.417 ± 0.012 | 0.099 ± 0.017 | 0.097 ± 0.019 | 0.532 ± 0.012 | 0.524 ± 0.012 | 0.573 ± 0.013 | 0.522 ± 0.011 | 0.033 ± 0.058 | 0.033 ± 0.058 | 0.417 ± 0.012 | 0.422 ± 0.010 | 0.451 ± 0.016 | -0.041 ± 0.007 |
| sdft_reference_ema_adapter_forward_kl | instrdialog | 3/3 | complete | 0.000 ± 0.000 | 0.004 ± 0.006 | 0.002 ± 0.003 | 0.006 ± 0.010 | 0.053 ± 0.006 | 0.045 ± 0.005 | 0.052 ± 0.001 | 0.142 ± 0.021 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.004 ± 0.006 | 0.000 ± 0.000 | 0.002 ± 0.003 | -0.002 ± 0.003 |
| sdft_reference_ema_adapter_forward_kl | instrdialogpp | 3/3 | complete | 0.000 ± 0.000 | 0.026 ± 0.022 | 0.000 ± 0.000 | 0.060 ± 0.059 | 0.071 ± 0.021 | 0.063 ± 0.020 | 0.078 ± 0.014 | 0.183 ± 0.065 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.026 ± 0.022 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
