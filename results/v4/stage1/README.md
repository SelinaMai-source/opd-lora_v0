# ACL 2027 · v4 Stage 1 阶段结果（26/36）

截至 2026-12-22 05:14 UTC。只收录已完成且通过校验的运行。空白项以 — 标示。Stage 2 等待人工确认。

训练使用 [代码 6d1f7395](https://github.com/SelinaMai-source/opd-lora_v0/tree/6d1f73953b53d37c1a5fa675571788099b6bb10e) 和 [统一评测协议](../../../docs/v4.md)。模型为 Llama 3.1 8B Instruct，固定任务顺序、Fixed-56、严格门控。

## 终局准确率

每个任务先按严格匹配计分，再对任务取等权平均。只有三个种子全部完成才报告均值和样本标准差。

| 任务流 | 方法 | 456 | 789 | 42 | 三种子均值 ± SD |
|---|---|---:|---:|---:|---:|
| InstrDialog | R + CE | 0.3074 | 0.3411 | — | — |
| InstrDialog | U + CE | 0.4032 | 0.3442 | — | — |
| InstrDialog | SDDR + CE | 0.3674 | 0.3747 | — | — |
| InstrDialog | SDDR + Vanilla OPSD | 0.4137 | — | — | — |
| InstrDialog | SDDR + Replay-only | 0.3537 | 0.3779 | 0.3916 | 0.3744 ± 0.0192 |
| InstrDialog | SDDR + Current + Replay | 0.3937 | 0.3768 | 0.3726 | 0.3811 ± 0.0111 |
| InstrDialog++ | R + CE | 0.4086 | 0.4335 | — | — |
| InstrDialog++ | U + CE | 0.4159 | 0.4366 | — | — |
| InstrDialog++ | SDDR + CE | 0.4090 | 0.4238 | — | — |
| InstrDialog++ | SDDR + Vanilla OPSD | 0.4227 | — | — | — |
| InstrDialog++ | SDDR + Replay-only | 0.4087 | 0.4544 | 0.4260 | 0.4297 ± 0.0231 |
| InstrDialog++ | SDDR + Current + Replay | 0.4284 | 0.4344 | 0.3970 | 0.4199 ± 0.0201 |

## 共同种子上的阶段性比较

以下五种方法在两条流上均已完成的种子为 456、789。Vanilla OPSD 的单种子结果可在上表单独查看。胜出判定以完整三种子配对为准。

| 方法 | InstrDialog | InstrDialog++ |
|---|---:|---:|
| R + CE | 0.3242 | 0.4210 |
| U + CE | 0.3737 | 0.4262 |
| SDDR + CE | 0.3711 | 0.4164 |
| SDDR + Replay-only | 0.3658 | 0.4315 |
| SDDR + Current + Replay | 0.3853 | 0.4314 |

## 门控检查

存活率按每次运行的有效蒸馏样本总数除以已采样的 rollout 总数计算。首轮两条流分别检查 30% 阈值。

| 流 | 作用域 | 种子 | 有效 / 已采样 | 存活率 | 首任务后零有效任务数 |
|---|---|---:|---:|---:|---:|
| InstrDialog | SDDR + Current + Replay | 42 | 619 / 947 | 65.4% | 0 / 18 |
| InstrDialog | SDDR + Current + Replay | 456 | 613 / 952 | 64.4% | 0 / 18 |
| InstrDialog | SDDR + Current + Replay | 789 | 620 / 942 | 65.8% | 0 / 18 |
| InstrDialog++ | SDDR + Current + Replay | 42 | 1313 / 1842 | 71.3% | 0 / 37 |
| InstrDialog++ | SDDR + Current + Replay | 456 | 1339 / 1850 | 72.4% | 0 / 37 |
| InstrDialog++ | SDDR + Current + Replay | 789 | 1305 / 1858 | 70.2% | 0 / 37 |
| InstrDialog | SDDR + Replay-only | 42 | 55 / 69 | 79.7% | 3 / 18 |
| InstrDialog | SDDR + Replay-only | 456 | 67 / 81 | 82.7% | 3 / 18 |
| InstrDialog | SDDR + Replay-only | 789 | 63 / 82 | 76.8% | 3 / 18 |
| InstrDialog++ | SDDR + Replay-only | 42 | 166 / 230 | 72.2% | 3 / 37 |
| InstrDialog++ | SDDR + Replay-only | 456 | 161 / 212 | 75.9% | 5 / 37 |
| InstrDialog++ | SDDR + Replay-only | 789 | 168 / 211 | 79.6% | 3 / 37 |

## 数据文件

- [runs.csv](runs.csv) 逐次终局准确率、历史准确率、Learning、BWT、对角线降幅、耗时和显存。
- [tasks.csv](tasks.csv) 各任务学习后及终局的严格匹配正确数、分母和门控计数。任务编号从 0 开始。
- [summary.json](summary.json) 原始数值汇总及逐任务门控记录。未完成配对的比较结论为 null。
- [pilot_review.json](pilot_review.json) 与 [stage1_review.json](stage1_review.json) 记录首轮门控和当前审核状态。
- [snapshot.json](snapshot.json) 记录训练版本、数据和模型摘要、已完成运行的来源校验值及尚未收录的运行。
