# Experiment tables

Scope selection at λ = 0.2. See the separate calibration analysis.

Entries are means ± sample SD over the specified seeds. Incomplete rows are omitted.
Acc, Hist, Learn and BWT weight tasks equally. The 2T−1 schedule does not observe peak forgetting.
Time is training time in seconds, excluding formal evaluations. Rollouts count sampled sequences including SERS infills.
Token F1 and ROUGE-L average final examples. Task-aware accuracy averages tasks. Peak memory is allocated GPU memory.

## Stage 1 · λ = 0.2 · seeds 456, 789, 42

| Stream | Method | Acc ↑ | Hist ↑ | Learn ↑ | BWT ↑ | Time ↓ | Rollouts ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| instrdialog | r_ce | 0.3354 ± 0.0257 | 0.3541 ± 0.0272 | 0.3821 ± 0.0175 | -0.0493 ± 0.0096 | 422.9 ± 3.5 | 0.0 ± 0.0 |
| instrdialog | u_ce | 0.3677 ± 0.0312 | 0.3881 ± 0.0330 | 0.3891 ± 0.0145 | -0.0226 ± 0.0231 | 414.9 ± 6.9 | 0.0 ± 0.0 |
| instrdialog | sddr_ce | 0.3660 ± 0.0096 | 0.3856 ± 0.0113 | 0.3856 ± 0.0043 | -0.0207 ± 0.0145 | 417.0 ± 14.9 | 0.0 ± 0.0 |
| instrdialog | sddr_vanilla | 0.3842 ± 0.0256 | 0.4056 ± 0.0270 | 0.3961 ± 0.0115 | -0.0126 ± 0.0272 | 1137.2 ± 97.4 | 1053.0 ± 0.0 |
| instrdialog | sddr_replay | 0.3744 ± 0.0192 | 0.3948 ± 0.0198 | 0.3828 ± 0.0112 | -0.0089 ± 0.0179 | 478.8 ± 13.0 | 77.3 ± 7.2 |
| instrdialog | sddr_current_replay | 0.3811 ± 0.0111 | 0.4015 ± 0.0116 | 0.3898 ± 0.0043 | -0.0093 ± 0.0111 | 923.1 ± 37.3 | 947.0 ± 5.0 |
| instrdialogpp | r_ce | 0.4241 ± 0.0136 | 0.4343 ± 0.0128 | 0.4572 ± 0.0099 | -0.0339 ± 0.0089 | 1142.1 ± 40.2 | 0.0 ± 0.0 |
| instrdialogpp | u_ce | 0.4272 ± 0.0105 | 0.4376 ± 0.0095 | 0.4588 ± 0.0127 | -0.0325 ± 0.0077 | 1141.0 ± 53.2 | 0.0 ± 0.0 |
| instrdialogpp | sddr_ce | 0.4279 ± 0.0212 | 0.4383 ± 0.0219 | 0.4533 ± 0.0063 | -0.0262 ± 0.0242 | 1107.4 ± 21.3 | 0.0 ± 0.0 |
| instrdialogpp | sddr_vanilla | 0.4228 ± 0.0051 | 0.4331 ± 0.0063 | 0.4577 ± 0.0050 | -0.0358 ± 0.0086 | 2380.5 ± 169.2 | 2049.7 ± 0.6 |
| instrdialogpp | sddr_replay | 0.4297 ± 0.0231 | 0.4406 ± 0.0237 | 0.4556 ± 0.0073 | -0.0266 ± 0.0163 | 1253.6 ± 25.9 | 217.7 ± 10.7 |
| instrdialogpp | sddr_current_replay | 0.4199 ± 0.0201 | 0.4304 ± 0.0198 | 0.4585 ± 0.0033 | -0.0396 ± 0.0193 | 2097.5 ± 90.0 | 1850.0 ± 8.0 |

| Stream | Method | Diagonal drop ↓ | Token F1 ↑ | ROUGE-L ↑ | Task-Aware Acc ↑ | Peak GiB ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| instrdialog | r_ce | 0.0548 ± 0.0090 | 0.4319 ± 0.0341 | 0.4278 ± 0.0343 | 0.3379 ± 0.0253 | 16.9908 ± 0.0000 |
| instrdialog | u_ce | 0.0444 ± 0.0296 | 0.4535 ± 0.0493 | 0.4500 ± 0.0481 | 0.3716 ± 0.0331 | 16.9908 ± 0.0000 |
| instrdialog | sddr_ce | 0.0367 ± 0.0124 | 0.4531 ± 0.0132 | 0.4501 ± 0.0124 | 0.3670 ± 0.0090 | 16.9908 ± 0.0000 |
| instrdialog | sddr_vanilla | 0.0293 ± 0.0191 | 0.4723 ± 0.0246 | 0.4686 ± 0.0246 | 0.3860 ± 0.0241 | 17.5152 ± 0.0000 |
| instrdialog | sddr_replay | 0.0363 ± 0.0216 | 0.4623 ± 0.0326 | 0.4591 ± 0.0322 | 0.3765 ± 0.0185 | 16.9908 ± 0.0000 |
| instrdialog | sddr_current_replay | 0.0319 ± 0.0085 | 0.4706 ± 0.0139 | 0.4667 ± 0.0135 | 0.3835 ± 0.0110 | 17.5152 ± 0.0000 |
| instrdialogpp | r_ce | 0.0488 ± 0.0136 | 0.5320 ± 0.0199 | 0.5248 ± 0.0191 | 0.4262 ± 0.0144 | 20.0414 ± 0.0000 |
| instrdialogpp | u_ce | 0.0475 ± 0.0083 | 0.5396 ± 0.0115 | 0.5335 ± 0.0119 | 0.4287 ± 0.0146 | 20.0414 ± 0.0000 |
| instrdialogpp | sddr_ce | 0.0445 ± 0.0225 | 0.5279 ± 0.0204 | 0.5202 ± 0.0200 | 0.4298 ± 0.0215 | 20.0414 ± 0.0000 |
| instrdialogpp | sddr_vanilla | 0.0497 ± 0.0066 | 0.5369 ± 0.0008 | 0.5301 ± 0.0002 | 0.4261 ± 0.0048 | 20.0668 ± 0.0000 |
| instrdialogpp | sddr_replay | 0.0416 ± 0.0143 | 0.5388 ± 0.0210 | 0.5321 ± 0.0204 | 0.4330 ± 0.0216 | 20.0668 ± 0.0000 |
| instrdialogpp | sddr_current_replay | 0.0596 ± 0.0207 | 0.5232 ± 0.0259 | 0.5162 ± 0.0252 | 0.4219 ± 0.0209 | 20.0668 ± 0.0000 |
