# Gradient and divergence diagnostics

Llama 3.1 8B Instruct, Order A, seed 456. Gradients are aggregated over eligible batches. JSD is averaged over effective presentations within each source. All six runs are separate from the main tables.

## Gradient cosines and norms

| Method | Stream | Nonzero batches | diag.grad_cos_mean | diag.grad_cos_neg_frac | diag.opsd_gnorm_mean | Effective / sampled |
|---|---|---:|---:|---:|---:|---:|
| r_opsd | InstrDialog | 527 | 0.252904 | 0.189753 | 0.190107 | 1053 / 1053 |
| r_opsd | InstrDialog++ | 1036 | 0.321422 | 0.206564 | 0.166324 | 2049 / 2049 |
| sddr_vanilla | InstrDialog | 527 | 0.319999 | 0.148008 | 0.172716 | 1053 / 1053 |
| sddr_vanilla | InstrDialog++ | 1036 | 0.323796 | 0.215251 | 0.157673 | 2051 / 2051 |
| sddr_replay | InstrDialog | 51 | 0.212497 | 0.254902 | 0.177652 | 52 / 79 |
| sddr_replay | InstrDialog++ | 155 | 0.163994 | 0.341935 | 0.159051 | 163 / 213 |

## Mean JSD by source

Each cell gives a mean with its effective sample count. A dash indicates no observations.

| Method | Stream | diag.opsd_current_mean | diag.opsd_compatible_replay_mean | diag.opsd_incompatible_replay_mean |
|---|---|---:|---:|---:|
| r_opsd | InstrDialog | 0.148272 (n=855) | 0.145509 (n=60) | 0.154701 (n=138) |
| r_opsd | InstrDialog++ | 0.134458 (n=1644) | 0.149531 (n=128) | 0.137861 (n=277) |
| sddr_vanilla | InstrDialog | 0.150224 (n=855) | 0.120937 (n=91) | 0.111005 (n=107) |
| sddr_vanilla | InstrDialog++ | 0.140343 (n=1644) | 0.176428 (n=196) | 0.114376 (n=211) |
| sddr_replay | InstrDialog | — (n=0) | 0.102538 (n=52) | — (n=0) |
| sddr_replay | InstrDialog++ | — (n=0) | 0.143538 (n=163) | — (n=0) |

Cosines compare CE gradients with weighted OPSD gradients. Negative fractions range from zero to one. Gating changes which batches and examples contribute. The contrasts are descriptive and restricted to Order A.
