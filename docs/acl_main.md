# ACL Main · 分阶段实验协议

这套方案在 [Stage 1](v4.md) 的 36 次筛选之后新增 134 次运行。旧版 112 次扩展清单仅保留用于复现。
[计划](../scripts/acl_plan.py)和[执行入口](../scripts/run_acl_main.py)分别固定设计和放行条件。没有自动跨过审核点的命令。

| 阶段 | 次数 | 模型与顺序 | 方法 | 种子 |
|---|---:|---|---|---|
| 1 | 12 | Llama A | 仅兼容回放蒸馏，λ 为 0.5、1.0 | 456、789、42 |
| 2 | 48 | Llama A | SFT、R+OPSD、SDFT、KPIG、FOREVER、SERS、CLoRA、SLoRA | 456、789、42 |
| 3 | 20 | Llama A | R+CE、U+CE、SDDR+CE、SDDR+Vanilla OPSD、仅兼容回放蒸馏 | 2024、2025 |
| 4A | 24 | Qwen A | R+CE、SDDR+CE、FOREVER、仅兼容回放蒸馏 | 456、789、42 |
| 4B | 24 | Llama B | 同 4A | 456、789、42 |
| 5 | 6 | Llama A | R+OPSD、SDDR+Vanilla OPSD、仅兼容回放蒸馏，打开机制诊断 | 456 |

每行均含 InstrDialog 和 InstrDialog++。两条流有共享任务，按流分别报告。A 是固定原顺序。
B 由 [prepare_order](../scripts/v4_order.py) 以种子 2027 针对各流生成一次，写入 `benchmark/v4_order_b`。
保留原任务 ID 来划分 45 条训练样本与 5 条监控样本，当前样本池的随机顺序与记忆抽样也按原 ID 初始化。
历史池、回放位置和预算随任务实际到达顺序变化。两种泛化实验预先固定 FOREVER 代表外部回放方法。
单个额外顺序只能检验这一次顺序扰动。

## 决策和复用

1. 复核全部 36 次筛选的配置、提交、有效样本、更新步数和评测覆盖。仅回放变体须在每条流的三种子 Acc 均值上分别超过 U+CE 和 SDDR+CE。结合逐种子差值、门控存活率和零有效任务数进行人工审核。
2. 新增两个 λ 各 6 次。λ = 0.2 使用 Stage 1 的相同 6 次，仅回放变体统一使用温度 0.5、正 Token F1 及最大 4 倍词长比。三档保持相同的训练监控划分。
3. [校准报告](../scripts/acl_review.py)取终局各任务 5 条训练监控样本的准确率，依次对任务、种子、流等权平均，分数相同取较小 λ。监控样本已用于回放调度，分数具有适应性。校准排序不读取正式评测分数。底层仍保存所有评测记录，统一报告在 λ 确认前隐藏新增校准组的成绩。
4. 人工确认唯一 λ 后，锁定选值与推荐值。四个后续阶段的仅回放变体共享该权重。R+OPSD 与 SDDR+Vanilla OPSD 保持 λ = 0.2、温度 1.0。五种子表从 Stage 1 或相应校准组取前三个种子，另加两个新种子。诊断、其他 λ、模型和顺序均独立汇总。

## 统一指标与证据

每个任务训练后评本任务，最后一次评全部任务，合计 2T−1 个单元格。使用[去重的自建留出集](v4.md)，每条流分别有 950 和 1,890 个评测输入。严格匹配用同一规范化与多参考规则。
令 A(i,j) 为学完任务 i 时在任务 j 上的严格准确率。

| 主表列 | 字段 | 定义 |
|---|---|---|
| Acc ↑ | `seen_avg_score` | 终局 T 个任务的 A(T,j) 均值 |
| Hist ↑ | `historical_accuracy` | 终局前 T−1 个任务的均值 |
| Learn ↑ | `learning_accuracy` | T 个 A(j,j) 的均值 |
| BWT ↑ | `bwt` | 对 j < T 平均 A(T,j) − A(j,j) |
| Time ↓ | `total_training_seconds` | 每段进入方法钩子至训练返回的墙钟秒数之和，包含训练监控，排除正式评测、模型加载和等待时间 |
| Rollouts ↓ | `rollout_sampled_examples` | 训练阶段实际随机采样的序列数，在质量筛选前计数，含 SDFT 空样本及 SERS 随机补全 |

附录按任务平均正对角线降幅 max(0, A(j,j) − A(T,j))，只计 j < T。稀疏轨迹上峰值遗忘 F 留空。
Token F1、ROUGE-L 按终局样本平均，Task-Aware Acc 按终局任务平均。峰值显存按任务取训练与正式评测期间 CUDA 最大已分配字节数，除以 2³⁰。
SERS 的贪心标签生成次数另存。采样数不能代表全部算力开销。

[统一汇总](../scripts/acl_metrics.py)只对完整的预定种子集报告均值和样本标准差。按相同模型、顺序、流和训练种子配对，保留不同方法内部的打乱策略和多参考抽样。
五种子表给出逐种子 Acc 差值、胜平负、全部 5⁵ 次有放回配对重抽样的百分位区间及双侧精确 Wilcoxon 符号秩检验。去除零差、并列取平均秩。五对观测的最小双侧 p 值为 0.0625。多项比较及已有筛选均使结果适合探索性解读。
Pareto 前沿使用每条流三种子均值，方向为耗时更少、准确率更高。

[机制日志](v4_diagnostics.md)仅在第 5 步启用。记录有蒸馏项的批次上 CE 与 λ·OPSD 的梯度范数、余弦及负余弦比例。按当前、兼容回放、不兼容回放分组记录呈现量、有效量、有效样本的 JSD 与师生熵分布。被门控跳过的样本没有教师分数，对应分布可为空。兼容与不兼容的直接比较使用两个无门控对照。

## 对齐范围

沿用 Stage 1 的 BF16、q/v LoRA、2e-4 学习率、Fixed-56 及解码上限。Qwen 使用同样的用户内容构造和自身的原生聊天模板与停止标记。
[外部方法](v4.md)为本地适配版本，统一使用单个部署适配器和无需任务 ID 的推理。SDFT 训练保留额外 EMA 教师，KPIG 训练保留上一任务快照。KPIG 以评测模式计算信息增益及教师分数，进入回放阶段后对混合批次施加掩码 JSD。不同方法的辅助内存、实际生成量和前向次数各有差异。

## 离线操作

使用[已配置的环境变量](v4.md)，`OPD_RUN_ROOT` 指向原 Stage 1 根目录，后续运行独立写入 `$ACL_ROOT/runs/acl_main`。固定同一份干净的代码签出用于注册、启动和恢复。
注册检查两种模型、SimCSE 和两份顺序的文件摘要，固定 134 个编号并生成 12 份校准配置。其余 122 份配置在 λ 确认后生成。

```bash
CUDA_VISIBLE_DEVICES='' python -B -m scripts.run_acl_main --register-only
CUDA_VISIBLE_DEVICES='' python -B -m scripts.run_acl_main --report-only
CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PWD:$OPD_INSCL_DEPS" python -B -m scripts.smoke_v4_cpu --acl-main
```

CPU 冒烟测试用合成提示、微型随机模型和固定生成结果，执行真实 LoRA 更新。SERS 补全由测试桩提供。该检查无法估算 8B 运行时间或显存。

第一次审批使用 `stage1_review.json` 中的 `summary_digest`。第二次审批使用 `calibration_review.json` 中的 `review_digest` 和明确选定的 λ。两条命令在各自审核完成后分开运行。

```bash
CUDA_VISIBLE_DEVICES=0 python -B -u -m scripts.run_acl_main --calibrate --approve-summary "$STAGE1_DIGEST"
```

```bash
CUDA_VISIBLE_DEVICES=0 python -B -u -m scripts.run_acl_main --followup --approve-calibration "$CALIBRATION_DIGEST" --selected-lambda "$REVIEWED_LAMBDA"
```

组间顺序固定。每次运行前检查 GPU 空闲、磁盘余量、注册摘要及审批记录。主目录下的 `PAUSE` 阻止后续启动。重用同一条已审核命令可跳过已完成的运行。标准回放方法从兼容的任务边界检查点恢复，外部适配方法从中断的运行开头重试。
各组有独立的 manifest、status 和 summary。每组结束刷新 `report.json` 和 `report.md`，可用 `--report-only` 重建表格。

## 后台运行和断点续跑

首次放行后，`runs/acl_main/lambda_decision.json` 保存已经确认的权重与校准摘要。此时可以使用 [nohup 守护脚本](../scripts/acl_nohup.py) 监督同一批运行。保留登记时的训练签出和原有环境变量。守护脚本可以在独立的结果签出中更新。

在已登记的训练签出目录中执行以下命令，`WATCHER` 指向结果签出中的 `scripts/acl_nohup.py`。

```bash
export CUDA_VISIBLE_DEVICES=0
nohup setsid python -B -u "$WATCHER" </dev/null >>"$ACL_ROOT/logs/acl_followup_nohup.log" 2>&1 &
```

- 守护进程使用独占锁。若已有队列或训练子进程仍存活，守护进程只观察进度。若队列意外退出，守护进程按原注册清单和审核记录重新启动。在相同进度上连续三次启动失败时会停止重试，状态写入 `runs/acl_main/supervisor.json`。
- 每次恢复跳过已完成的运行。标准回放方法每个任务完成后原子保存 LoRA、优化器、记忆与监控状态、随机状态和指标。中断时从最近完整的任务边界恢复。外部适配方法从中断的那次运行的首任务重试。保留原始尝试目录和检查点。
- `runs/acl_main/PAUSE` 暂停后续启动。创建 `runs/acl_main/STOP_SUPERVISOR` 仅停止监督。SSH 断开后后台进程继续工作。机器重启后需要重新启动守护进程，使用相同的持久化数据目录。
- 队列日志位于 `logs/acl_main_followup.log`。在运行过程中检查每一组的 `status.json` 与 `summary.json`，全局报告在每组完成时刷新。

## CLoRA 长文本显存修复

InstrDialog++ 的首个 CLoRA 运行在任务 27（从 0 开始）生成长文本交叉熵时显存不足。原始尝试保留在运行历史中。仅该方法在该流的三个种子统一使用新的执行版本。序列长度至少为 1,024 的批次仍执行一次相同的模型前向，按右移后的标签筛选非忽略位置，再将这些位置的 logits 转为 FP32 并计算逐 token 平均交叉熵。保留原批大小、2,048 token 上限、样本、优化器、正则项和更新次数。小模型测试比较了损失、梯度、dropout 随机状态和更新后的 LoRA 参数。

原注册文件保持不变。恢复操作根据真实 OOM 记录生成独立的 `baselines/manifest.clora.json` 与 `baselines/clora_amendment.json`。仅更新上述三个运行的执行提交，其他运行从原始提交启动。执行日志逐次写入实际代码版本、配置摘要和 `clora_compact_ce_batches`。耗时表按成功运行计，失败尝试消耗单独记录。

需要恢复这次已登记的队列时，先在修复版本中调用 `scripts.run_acl_main.clora_amendment` 固定原清单摘要、补跑清单和执行版本。在修复版的干净签出中向已批准的 `--followup` 命令或 `scripts/acl_nohup.py` 追加 `--clora-recovery "$ORIGINAL_CHECKOUT"`。该参数指向原训练提交的干净签出。

## SLoRA 长文本显存修复

SLoRA 在 InstrDialog++ 的种子 789 于同一任务、同一损失位置显存不足。保留该流已完成的种子 456。剩余两个种子采用上述相同的 FP32 交叉熵计算，记录 `slora_compact_ce_batches`。除该计算的内存布局外，所有训练参数和更新步骤相同。报告时间与显存时应披露该流的三个种子包含两种交叉熵实现。

`manifest.slora.json` 与 `slora_amendment.json` 保留上一版清单及变更范围。若恢复这批运行，在新签出中按顺序提供 `--clora-recovery "$ORIGINAL_CHECKOUT" --slora-recovery "$CLORA_CHECKOUT"`。两处路径分别指向已登记的原始和 CLoRA 修复签出。所有完成的尝试、原始配置、提交编号与失败记录均保留。
