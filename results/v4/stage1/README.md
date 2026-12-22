# ACL 2027 · v4 Stage 1 最终结果（36/36）

截至 2026-12-22 09:23 UTC。全部运行已通过逐任务校验。后续 λ 校准需要单独审核。

训练使用 [代码 6d1f7395](https://github.com/SelinaMai-source/opd-lora_v0/tree/6d1f73953b53d37c1a5fa675571788099b6bb10e) 和 [统一评测协议](../../../docs/v4.md)。模型为 Llama 3.1 8B Instruct，固定任务顺序、Fixed-56、严格门控。

## 终局准确率

每个任务先按严格匹配计分，再对任务取等权平均。只有三个种子全部完成才报告均值和样本标准差。

| 任务流 | 方法 | 456 | 789 | 42 | 三种子均值 ± SD |
|---|---|---:|---:|---:|---:|
| InstrDialog | R + CE | 0.3074 | 0.3411 | 0.3579 | 0.3354 ± 0.0257 |
| InstrDialog | U + CE | 0.4032 | 0.3442 | 0.3558 | 0.3677 ± 0.0312 |
| InstrDialog | SDDR + CE | 0.3674 | 0.3747 | 0.3558 | 0.3660 ± 0.0096 |
| InstrDialog | SDDR + Vanilla OPSD | 0.4137 | 0.3674 | 0.3716 | 0.3842 ± 0.0256 |
| InstrDialog | SDDR + Replay-only | 0.3537 | 0.3779 | 0.3916 | 0.3744 ± 0.0192 |
| InstrDialog | SDDR + Current + Replay | 0.3937 | 0.3768 | 0.3726 | 0.3811 ± 0.0111 |
| InstrDialog++ | R + CE | 0.4086 | 0.4335 | 0.4303 | 0.4241 ± 0.0136 |
| InstrDialog++ | U + CE | 0.4159 | 0.4366 | 0.4291 | 0.4272 ± 0.0105 |
| InstrDialog++ | SDDR + CE | 0.4090 | 0.4238 | 0.4508 | 0.4279 ± 0.0212 |
| InstrDialog++ | SDDR + Vanilla OPSD | 0.4227 | 0.4178 | 0.4279 | 0.4228 ± 0.0051 |
| InstrDialog++ | SDDR + Replay-only | 0.4087 | 0.4544 | 0.4260 | 0.4297 ± 0.0231 |
| InstrDialog++ | SDDR + Current + Replay | 0.4284 | 0.4344 | 0.3970 | 0.4199 ± 0.0201 |

## 同种子配对差值

下表为左侧方法减对手的终局 Acc，单位为百分点。胜数按同一任务流与训练种子配对。

| 任务流 | 方法 | 对手 | 456 | 789 | 42 | 均值 | 胜出 |
|---|---|---|---:|---:|---:|---:|---:|
| InstrDialog | SDDR + Replay-only | U + CE | -4.95 | +3.37 | +3.58 | +0.67 | 2/3 |
| InstrDialog | SDDR + Replay-only | SDDR + CE | -1.37 | +0.32 | +3.58 | +0.84 | 2/3 |
| InstrDialog | SDDR + Replay-only | SDDR + Vanilla OPSD | -6.00 | +1.05 | +2.00 | -0.98 | 2/3 |
| InstrDialog++ | SDDR + Replay-only | U + CE | -0.72 | +1.78 | -0.30 | +0.25 | 1/3 |
| InstrDialog++ | SDDR + Replay-only | SDDR + CE | -0.03 | +3.06 | -2.47 | +0.18 | 1/3 |
| InstrDialog++ | SDDR + Replay-only | SDDR + Vanilla OPSD | -1.41 | +3.66 | -0.19 | +0.69 | 1/3 |
| InstrDialog | SDDR + Current + Replay | U + CE | -0.95 | +3.26 | +1.68 | +1.33 | 2/3 |
| InstrDialog | SDDR + Current + Replay | SDDR + CE | +2.63 | +0.21 | +1.68 | +1.51 | 3/3 |
| InstrDialog | SDDR + Current + Replay | SDDR + Vanilla OPSD | -2.00 | +0.95 | +0.11 | -0.32 | 2/3 |
| InstrDialog++ | SDDR + Current + Replay | U + CE | +1.26 | -0.22 | -3.21 | -0.72 | 1/3 |
| InstrDialog++ | SDDR + Current + Replay | SDDR + CE | +1.94 | +1.06 | -5.38 | -0.79 | 2/3 |
| InstrDialog++ | SDDR + Current + Replay | SDDR + Vanilla OPSD | +0.57 | +1.67 | -3.09 | -0.29 | 2/3 |

均值筛选条件要求同一个变体在两条流上分别超过 U+CE 与 SDDR+CE。三种子筛选不能确立稳定提升或显著性。

- SDDR + Replay-only　达到均值筛选条件。
  - InstrDialog 对 U+CE 胜 2/3，对 SDDR+CE 胜 2/3。
  - InstrDialog++ 对 U+CE 胜 1/3，对 SDDR+CE 胜 1/3。
- SDDR + Current + Replay　未达到均值筛选条件。
  - InstrDialog 对 U+CE 胜 2/3，对 SDDR+CE 胜 3/3。
  - InstrDialog++ 对 U+CE 胜 1/3，对 SDDR+CE 胜 2/3。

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

- [tables.md](tables.md) 和 [tables.json](tables.json) 汇总主表六个指标及附录指标的均值和样本标准差。
- [runs.csv](runs.csv) 逐次终局准确率、历史准确率、Learning、BWT、对角线降幅、耗时和显存。
- [tasks.csv](tasks.csv) 各任务学习后及终局的严格匹配正确数、分母和门控计数。任务编号从 0 开始。
- [summary.json](summary.json) 原始数值汇总及逐任务门控记录。
- [pilot_review.json](pilot_review.json) 与 [stage1_review.json](stage1_review.json) 记录首轮门控和当前审核状态。
- [snapshot.json](snapshot.json) 记录训练版本、数据和模型摘要、已完成运行的来源校验值。
