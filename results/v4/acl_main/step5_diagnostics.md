# Step 5 · 机制诊断（6/6）

Llama 3.1 8B Instruct，顺序 A，种子 456。按有效批次汇总梯度统计，按有效呈现汇总各来源的 JSD。以下各行是独立诊断运行，未并入原主表。

## 梯度余弦与范数

| 方法 | 任务流 | 非零范数批次 | diag.grad_cos_mean | diag.grad_cos_neg_frac | diag.opsd_gnorm_mean | 有效蒸馏 / 采样 |
|---|---|---:|---:|---:|---:|---:|
| r_opsd | InstrDialog | 527 | 0.252904 | 0.189753 | 0.190107 | 1053 / 1053 |
| r_opsd | InstrDialog++ | 1036 | 0.321422 | 0.206564 | 0.166324 | 2049 / 2049 |
| sddr_vanilla | InstrDialog | 527 | 0.319999 | 0.148008 | 0.172716 | 1053 / 1053 |
| sddr_vanilla | InstrDialog++ | 1036 | 0.323796 | 0.215251 | 0.157673 | 2051 / 2051 |
| sddr_replay | InstrDialog | 51 | 0.212497 | 0.254902 | 0.177652 | 52 / 79 |
| sddr_replay | InstrDialog++ | 155 | 0.163994 | 0.341935 | 0.159051 | 163 / 213 |

## 各来源的平均 JSD

每格为均值和有效样本数，破折号表示没有有效观测。

| 方法 | 任务流 | diag.opsd_current_mean | diag.opsd_compatible_replay_mean | diag.opsd_incompatible_replay_mean |
|---|---|---:|---:|---:|
| r_opsd | InstrDialog | 0.148272（n=855） | 0.145509（n=60） | 0.154701（n=138） |
| r_opsd | InstrDialog++ | 0.134458（n=1644） | 0.149531（n=128） | 0.137861（n=277） |
| sddr_vanilla | InstrDialog | 0.150224（n=855） | 0.120937（n=91） | 0.111005（n=107） |
| sddr_vanilla | InstrDialog++ | 0.140343（n=1644） | 0.176428（n=196） | 0.114376（n=211） |
| sddr_replay | InstrDialog | —（n=0） | 0.102538（n=52） | —（n=0） |
| sddr_replay | InstrDialog++ | —（n=0） | 0.143538（n=163） | —（n=0） |

余弦比较 CE 与加权 OPSD 梯度，负值比例以 0 到 1 表示。门控改变了进入统计的批次和样本，不能直接比较相同样本上的冲突。顺序 A 的结果不能单独解释顺序 B。
