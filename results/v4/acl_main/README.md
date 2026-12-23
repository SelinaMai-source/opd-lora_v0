# ACL Main · 实验结果

[已登记的 134 次实验](plan.json)沿用 [Stage 1 的 36 次筛选](../stage1/)，详见[实验协议](../../../docs/acl_main.md)。

## Step 1 · 校准与选值

已完成两档新增 λ 的 12 次运行。根据[训练监控集审核记录](calibration/)锁定[全篇 λ = 0.2](lambda_decision.json)。锁定后统一披露[三档终局指标](sensitivity.md)与[逐种子结果](sensitivity.json)。

## Step 2–5 · 已放行

| 组别 | 计划次数 | 条件 |
|---|---:|---|
| 基线 | 48 | 两个锚点和六个本地适配方法 |
| 五种子消融 | 20 | 新增 2024 与 2025 |
| 第二个模型 | 24 | Qwen2.5-7B-Instruct，原顺序 |
| 第二个顺序 | 24 | Llama 3.1 8B Instruct，顺序 B |
| 机制诊断 | 6 | 三种策略，种子 456 |

## Step 2 · 48/48 已完成

[主表与附录](report.md) · [逐种子测量](report.json) · [运行版本和尝试记录](provenance.json)

Llama 3.1 8B Instruct、固定顺序 A 下，Replay-only 在 InstrDialog 的三种子 Acc 为 37.44%，比六个外部适配方法中最高的 KPIG 高 0.53 个百分点，比 SDDR + Vanilla OPSD 低 0.98 个百分点。在 InstrDialog++ 上，Replay-only 为 42.97%，比 FOREVER 低 0.09 个百分点。以下均为 Replay-only 减去同协议外部适配方法的均值差，单位为百分点。

| 外部方法 | InstrDialog ΔAcc | ΔHist | InstrDialog++ ΔAcc | ΔHist |
|---|---:|---:|---:|---:|
| SDFT | +6.49 | +6.81 | +14.81 | +15.24 |
| KPIG | +0.53 | +0.59 | +1.02 | +1.23 |
| FOREVER | +6.84 | +7.22 | −0.09 | +0.07 |
| SERS | +3.02 | +3.15 | +3.33 | +3.40 |
| CLoRA | +3.72 | +4.00 | +4.01 | +4.45 |
| SLoRA | +2.91 | +3.04 | +3.94 | +3.99 |

### 训练时间与留存

![训练时间与终局、历史准确率的三种子均值](frontier.svg)

相对 SDDR + Vanilla OPSD，Replay-only 每条流的训练加速分别为 2.38× 和 1.90×。Replay-only 在两条流均处于时间与 Hist 的非支配前沿。对时间与 Acc 的联合比较，在 InstrDialog++ 上 FOREVER 更快且 Acc 略高。圆环和虚线按观测均值确定，不包含不确定性判定。

[CLoRA](clora_amendment.json) 和 [SLoRA](slora_amendment.json) 各有一次长序列训练显存不足。重试期间保留全部样本和批大小，按[内存修复记录](../../../docs/acl_main.md)处理。失败尝试合计额外耗时 17.6 分钟，未计入成功运行的训练时间。SLoRA 在 InstrDialog++ 的种子 456 完成于修复前，另两个种子使用了修复版本。

## Step 3 · 20/20 已完成

每条流将 2024 和 2025 两个新增种子与原有三个种子按方法合并。[完整五种子表与配对检验](report.md)包含原始均值、样本标准差和所有对照。下表列出 Replay-only 相对 SDDR+CE 的 Acc 差值。

| 任务流 | Replay-only | SDDR+CE | 平均差（百分点） | 胜出 | 95% 配对 bootstrap 区间（百分点） | 精确双侧 Wilcoxon p |
|---|---:|---:|---:|---:|---:|---:|
| InstrDialog | 38.34% | 36.99% | +1.35 | 4/5 | [−0.17, 2.86] | 0.3125 |
| InstrDialog++ | 43.70% | 43.26% | +0.44 | 3/5 | [−1.24, 1.95] | 0.6250 |

两条流的区间均跨零。相对 U+CE，均值分别高 1.68 和 0.81 个百分点，配对胜数分别为 4/5 和 2/5。在 InstrDialog 中，Replay-only 对 Vanilla OPSD 胜出 4/5，受种子 456 单次落后 6 个百分点影响，五种子均值仍低 0.06 个百分点。五种子结果与上方三种子外部基线表分开报告。
