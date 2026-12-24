# Order B · InstrDialog++ 终局错例与末段回放

Llama 3.1 8B Instruct，种子 456、789、42。下文用 CE 指 `sddr_ce`，用 Replay 指 `sddr_replay`。重点分析[终局平均降幅超过 25 个百分点的 7 个任务](../order_b_tasks.md)。这 7 项为事后筛选。下文和 CSV 的 `stage_idx` 从 0 开始，原表位置等于 `stage_idx + 1`。

[38 个阶段的任务与参考答案](stage_task_metadata.csv) · [全部监控轨迹](monitor_trajectory.csv) · [回放与蒸馏计数](late_stage_replay_opsd.csv) · [24 条原始错例对照](#终局样本对照)

**最后一步出现了回放集中和监控下滑。** 训练 task294 时，Replay 在种子 789 和 42 上分别把 11 个回放位置中的 9 个和 10 个分给了另一项历史任务，7 个重点任务均未抽到。种子 456 抽到了其中 5 条，监控均值反而回升。这个现象支持排查回放分配，但不足以认定单一原因。

五个闭集任务中，**291 条仅 CE 正确的错例有 283 条（97.25%）仍输出了同任务的另一合法标签**。最明显的监控盲点出现在 task766，五条监控与五十条正式评测的标签完全相反。另两项任务要求抽取对话回答或对字母去重排序，错误形式不同。

## 配对与净差

跨方法逐种子核对全部 1,890 条终局记录的任务、样本序号、提示与参考答案，包含 `r_ce` 对照。七项任务各有 50 个输入，每个输入对应一个参考答案。严格匹配用存档的 `strict_match`，按[评测代码](../../../../core/evaluate.py)对预测和参考答案做相同的[规范化](../../../../core/normalize_answer.py)后复核，并与每项终局计数对齐。

分析单位为种子与评测输入的组合。共 1,050 对，444 对仅 CE 正确，去掉种子维度后覆盖 276 个不同的任务与样本序号组合，49 对仅 Replay 正确。按原表的等权任务宏平均，七项合计贡献 (49 − 444) ÷ 150 ÷ 38 × 100 = **−6.93 个百分点**。下表两个方向均保留，后续分型只看 444 条单向错例。

| 任务 | CE 对 / 150 | Replay 对 / 150 | 仅 CE 对（456 / 789 / 42） | 仅 CE 对合计 | 仅 Replay 对 | ΔAcc（百分点） |
|---|---:|---:|---:|---:|---:|---:|
| task636 | 122 | 63 | 21 / 8 / 44 | 73 | 14 | -39.33 |
| task576 | 105 | 30 | 18 / 37 / 25 | 80 | 5 | -50.00 |
| task611 | 92 | 52 | 16 / 17 / 17 | 50 | 10 | -26.67 |
| task1607 | 135 | 92 | 2 / 25 / 22 | 49 | 6 | -28.67 |
| task298 | 134 | 93 | 15 / 16 / 23 | 54 | 13 | -27.33 |
| task766 | 128 | 52 | 21 / 37 / 18 | 76 | 0 | -50.67 |
| task1500 | 137 | 76 | 10 / 22 / 30 | 62 | 1 | -40.67 |

## 单向错例分型

词数按原文空白切分，含标点的连续片段算一个词。前三个词数列为对应错例的均值，后五列为互斥计数。合计行按错例加权。

| task | n | gold_words | sddr_ce_words | sddr_replay_words | empty | contains_gold_or_verbose | other_valid_task_label | late_task_format_leak | other |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| task636 | 73 | 9.81 | 9.81 | 6.14 | 0 | 30 | 0 | 0 | 43 |
| task576 | 80 | 22.83 | 22.81 | 7.04 | 0 | 34 | 0 | 5 | 41 |
| task611 | 50 | 1.00 | 1.00 | 1.10 | 0 | 3 | 44 | 2 | 1 |
| task1607 | 49 | 2.04 | 2.04 | 2.96 | 0 | 0 | 49 | 0 | 0 |
| task298 | 54 | 1.00 | 1.00 | 1.00 | 0 | 0 | 54 | 0 | 0 |
| task766 | 76 | 1.00 | 1.00 | 1.00 | 0 | 0 | 76 | 0 | 0 |
| task1500 | 62 | 1.19 | 1.19 | 1.81 | 0 | 1 | 60 | 1 | 0 |
| 合计 | 444 | 6.52 | 6.52 | 3.27 | 0 | 68 | 283 | 8 | 85 |

### 判定顺序

1. `empty` 表示原始解码为空或仅含空白。
2. `other_valid_task_label` 表示规范化后恰好匹配本任务另一合法标签。依据任务说明以及训练和评测参考答案的标签并集，仅限 task611、task1607、task298、task766、task1500。优先判断可避免把 `not religious hate` 误当作给 `religious hate` 加了前缀。
3. `late_task_format_leak` 标记与末三项格式相似的候选。task1360 匹配单个 a–d 字母，排除本身使用同类选项的 task611 和输出字母序列的 task636。task306 要求原文已小写且规范化后等于该任务某条训练或评测参考答案，仅凭小写难以区分来源。task294 匹配规范化的 `none` 或以 `to ` 开头的短语。
4. `contains_gold_or_verbose` 表示规范化后按词边界包含完整参考答案，或原始输出多于 3 词。68 条中 20 条包含完整参考答案，48 条仅满足长度条件。task636 和 task576 的参考答案常超过 3 词，此项不能直接当成长篇解释。
5. `other` 收录余下记录。task636 的 `-1` 是无字母时的占位输出，归入该项。

8 条末任务格式候选均来自种子 42，共 2 条 `None`（忽略大小写）和 6 条以 `to ` 开头的输出。两个模式也可自然出现在其他任务中。另有 task611 的 44 条单字母和 task636 的 3 条单字母与 task1360 的选项重合，未计入这 8 条。终局文本无法单独证明发生了跨任务覆盖。

### 标签是否集中

下表每格统计 Replay 在该任务**全部 50 个输入**上的最高频规范化输出及次数，避免只看错例时放大集中程度。

| 任务 | 456 | 789 | 42 |
|---|---|---|---|
| task611 | a（39/50） | b（27/50） | a（30/50） |
| task1607 | religious hate（31/50） | not religious hate（49/50） | not religious hate（49/50） |
| task298 | yes（37/50） | no（45/50） | yes（46/50） |
| task766 | accepted（28/50） | accepted（46/50） | rejected（26/50） |
| task1500 | moderate（18/50） | cheap（45/50） | don't care（41/50） |

- **task766** 的 50 个评测参考答案全部为 `rejected`，划出监控集前的 50 个训练样本中有 28 个 `accepted` 和 22 个 `rejected`。76 个单向错例都从 `rejected` 变成 `accepted`。这批评测只能反映对 `rejected` 的命中率，无法判断另一类的召回率。
- **task1500** 在种子 789 和 42 分别集中到 Cheap 和 Don’t Care。task298 在这两个种子的偏向也相反。task1607 则在两个种子上均有 49/50 输出 `not religious hate`。
- **task611** 的 50 条单向错例有 26 条参考答案是 C，而 C 在评测中的占比为 15/50。**task1500** 的 62 条单向错例中，18 条对应 Cheap（评测占比 19/50），22 条对应 Expensive。该任务的错误分布随种子变化，Cheap 错例在种子 456、789、42 分别有 2、0、16 条。
- **task576** 要从对话中找出回答。80 条单向错例里，CE 有 80 条、Replay 有 16 条与输入的某一整行在相同规范化后匹配。Replay 有 72 条比参考答案短，43 条仅有 1–3 词。
- **task636** 要提取不重复的字母并排序，指令规定仅在输入没有字母时输出 `-1`。73 条单向错例里有 40 条输出 `-1`，其余可见字母遗漏、追加或重复。

## 监控变化发生在哪一步

这里的监控是每个任务固定留出的 5 条训练样本。正式评测只在任务刚学完时和终局覆盖该任务。两者的样本不同，无法从监控还原正式准确率逐步变化的时间点。

以三个种子等权计算，下表给出 7 项全部学完之后的阶段末监控准确率。每个任务每格为 **CE / Replay**，单位为 %。末行固定跟踪同一批 7 个任务。

| 目标任务 | 34 · task1500 | 35 · task1360 | 36 · task306 | 37 · task294 |
|---|---:|---:|---:|---:|
| task636 | 100.0 / 80.0 | 86.7 / 53.3 | 100.0 / 93.3 | 93.3 / 53.3 |
| task576 | 60.0 / 40.0 | 46.7 / 46.7 | 33.3 / 33.3 | 33.3 / 6.7 |
| task611 | 73.3 / 73.3 | 60.0 / 66.7 | 66.7 / 86.7 | 73.3 / 60.0 |
| task1607 | 100.0 / 93.3 | 100.0 / 86.7 | 100.0 / 73.3 | 100.0 / 73.3 |
| task298 | 100.0 / 73.3 | 93.3 / 93.3 | 100.0 / 80.0 | 100.0 / 60.0 |
| task766 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 |
| task1500 | 100.0 / 93.3 | 100.0 / 46.7 | 100.0 / 86.7 | 93.3 / 53.3 |
| 七项均值 | 90.48 / 79.05 | 83.81 / 70.48 | 85.71 / 79.05 | 84.76 / 58.10 |

- 从 36 到 37，Replay 的七项均值下降 **20.95 个百分点**，CE 下降 **0.95 个百分点**。固定看此前全部 37 项，Replay 从 42.52% 降至 35.50%，CE 从 46.13% 降至 44.86%。七项按终局降幅选取，不能直接代表整条流。
- task1500 的 Replay 监控先降、再升、再降。正式评测从学完时的 85.33% 降到 50.67%，CE 则从 89.33% 升至 91.33%。**−40.67 个百分点是终局方法间的差值**，Replay 自身下降 34.67 个百分点。task766 对应的 Replay 变化为 72.00% → 34.67%，CE 为 78.00% → 85.33%。参见[逐任务计数](../tasks.csv)。

### 五条监控能看到哪些标签

三个训练种子、两种方法的监控划分完全一致，固定划分种子为 456。逐条比对了原始训练行、监控索引和日志中的样本键。

| 任务 | 五条监控的参考标签 | 监控未覆盖的正式评测标签 | 仅 CE 正确且属于该标签 |
|---|---|---|---:|
| task766 | accepted × 5 | rejected 50/50 | 76/76 |
| task611 | B × 3、A × 1、D × 1 | C 15/50 | 26/50 |
| task1500 | Expensive × 2、Moderate × 2、Don't Care × 1 | Cheap 19/50 | 18/62 |

task766 的 45 条拟合样本含 23 条 accepted、22 条 rejected。三个种子的记忆池也都包含两类。**两种方法从阶段 32 到 37 的监控始终为 5/5，退化分一直为零**。此时监控无法发现 rejected 召回率下降，SDDR 仍可通过兼容任务抽样等途径抽到它。该任务的正式评测只能定位到学完至终局的区间。

## 最后一步的回放去了哪里

表中首抽概率取自当阶段训练前的 `sddr_initial_probabilities`。每个种子和方法有 11 个回放位置。“最常回放”括号内是该任务的实际次数。七项监控变化为阶段 37 末减阶段 36 末，单位为百分点。

| 种子 | 方法 | 最常回放 | 该任务阶段初退化分 | 该任务首抽概率 | 七项首抽概率之和 | 七项回放次数 | 七项监控变化 |
|---|---|---|---:|---:|---:|---:|---:|
| 456 | CE | task1501（3） | 0.4 | 22.93% | 14.10% | 1 | −2.86 |
| 456 | Replay | task848（6） | 0.6 | 50.81% | 16.83% | 5 | +5.71 |
| 789 | CE | task576（3） | 0.6 | 50.08% | 63.73% | 6 | +8.57 |
| 789 | Replay | task459（9） | 0.8 | 70.49% | 7.95% | 0 | −40.00 |
| 42 | CE | task459（6） | 0.4 | 23.68% | 33.77% | 3 | −8.57 |
| 42 | Replay | task082（10） | 1.0 | 73.74% | 7.82% | 0 | −28.57 |

在这两次七项均未抽到的运行中，该步的有效蒸馏分别为 7/11 和 10/11，全部来自其他历史任务。由此可以排除这七项在该步直接接受 OPSD。其他任务更新造成的干扰、之前的蒸馏、回放分配与训练顺序仍可能共同影响结果。按[抽样实现](../../../../methods/v4_replay.py)，退化分的 softmax 温度为 0.1，兼容任务均匀分量为 0.25。五条监控只需少答对一条，退化分就可能上升 0.2，在 softmax 分量中相对权重可变为原来的约 7.39 倍。首抽概率不等于整段频率，任务池耗尽后会重新归一化。

### 七项回放与有效蒸馏

下表合并三个种子。末五步为 33–37，全程为 0–37。回放列按 **CE / Replay** 排列，采样和有效列只列 Replay，CE 的 OPSD 全为零。

| 任务 | 末五步回放 | 采样 | 有效 | 全程回放 | 采样 | 有效 |
|---|---:|---:|---:|---:|---:|---:|
| task636 | 0 / 9 | 0 | 0 | 101 / 102 | 47 | 31–47 |
| task576 | 11 / 4 | 0 | 0 | 212 / 203 | 40 | 28–39 |
| task611 | 27 / 14 | 14 | 1–12 | 106 / 89 | 47 | 6–37 |
| task1607 | 2 / 1 | 1 | 0–1 | 20 / 11 | 9 | 8–9 |
| task298 | 5 / 2 | 2 | 0–2 | 10 / 4 | 4 | 1–4 |
| task766 | 2 / 3 | 3 | 0–3 | 2 / 3 | 3 | 0–3 |
| task1500 | 4 / 7 | 7 | 2–7 | 4 / 7 | 7 | 2–7 |
| 七项联合 | 51 / 40 | 27 | 6–22 | 455 / 419 | 157 | 82–142 |

末五步的 165 次 Replay 回放中，113 次兼容，111 次采样，72 次有效。task636、task576 在该窗口分别回放 9 次和 4 次，因形态不兼容，均没有直接参与 OPSD。task1500 在每个种子都抽到了回放。种子 42 的两种方法对该任务仅在阶段 36 回放了两条样本，在从 0 编号的呈现位置 10、28 上的样本哈希逐一相同，参考答案均为 Moderate。终局 CE 答对 45/50，Replay 答对 16/50。该例无法用该任务自身缺少回放来解释，其他任务的回放与此前训练轨迹仍有差异。

**有效次数的可识别范围。** Order B 未打开逐样本诊断。日志保留每阶段的实际采样、质量筛除和有效总数，以及每条回放的来源和范围资格。分词长度核验只用了本地分词器，排除了种子 789 在阶段 17、34、35 各一条过长的兼容回放。若该阶段目标集合采样 k 次，全阶段有效 E 次、因质量跳过 Q 次，则该集合的有效次数介于 `max(0, k − Q)` 与 `min(k, E)` 之间。按阶段和种子分别求界后再相加。七项联合界直接对七项集合计算，不能把各项边界相加。区间表示日志允许的取值范围，没有统计置信度含义。

### 如何读取三份 CSV

- [任务画像](stage_task_metadata.csv)中，`sample_golds_3` 为 JSON 数组。按训练集原顺序从 45 条拟合样本中取每行首个参考答案，优先取不同文本，不足时用其他训练行补齐。多参考先对同一输入的各答案词数取平均，再对输入等权平均。超过半数输入的平均答案长度不超过 3 词记为 short。历史兼容要求形态一致且均长之比不超过 2。已核对六次运行与训练集重算结果。
- [监控轨迹](monitor_trajectory.csv)中，`is_focus=1` 筛选七项。阶段末的 `monitor_acc` 来自训练留出集，`peak_monitor_acc` 含本阶段，`best_historical_accuracy` 取更新前峰值，首次出现用当期值。`degradation_score` 为当期峰值减当期准确率。`selector_degradation_pre` 为安排本次回放时用的上一步退化分，新任务留空。`all_seen_mean` 对各列的已有观测按任务等权平均，阶段初列只包含历史任务。
- [回放与蒸馏](late_stage_replay_opsd.csv)按 `row_type` 筛选表 A 的 `A_stage`、表 B 的 `B_window` 或 `B_stage`。窗口含两端，`focus_7` 为七项联合行。`opsd_effective_exact=0` 时有效次数留空，读取 `opsd_effective_min` 和 `opsd_effective_max`。表 A 的长序列和范围跳过次数统计整批 56 条呈现。表 A 的 `replay_task_counts` 是来源任务计数的 JSON 对象，最高频任务并列时取较早的任务。表 B 阶段行的 `target_initial_probability` 为首次抽取目标集合的概率，尚无该历史任务时留空。
- 原始配对在每个种子均有 407 个回放位置，同一位置抽中同一样本的次数分别为 102、102、114。结果描述的是两种完整训练策略。现有记录无法单独估计固定回放轨迹时门控的影响，也没有 Order B 的梯度余弦证据。

## 终局样本对照

每项任务每个种子从单向错例中无放回抽 2 条，共 24 条。按下表任务顺序及 456、789、42 的次序使用 Python `random.Random(42).sample`，候选按任务内评测序号升序排列。序号从 0 开始，同一输入可以在不同种子出现。下表保留原始答案文本，换行显示为 ↵。task766 此处的重复标签与其单类别评测集有关。

### task766

| task | seed | idx | gold | pred_sddr_ce | pred_sddr_replay | pred_r_ce |
|---|---:|---:|---|---|---|---|
| task766 | 456 | 49 | rejected | rejected | accepted | rejected |
| task766 | 456 | 7 | rejected | rejected | accepted | accepted |
| task766 | 789 | 3 | rejected | rejected | accepted | accepted |
| task766 | 789 | 24 | rejected | rejected | accepted | rejected |
| task766 | 42 | 19 | rejected | rejected | accepted | accepted |
| task766 | 42 | 47 | rejected | rejected | accepted | accepted |

### task1500

| task | seed | idx | gold | pred_sddr_ce | pred_sddr_replay | pred_r_ce |
|---|---:|---:|---|---|---|---|
| task1500 | 456 | 10 | Don't Care | Don't Care | Moderate | Moderate |
| task1500 | 456 | 7 | Don't Care | Don't Care | Moderate | Moderate |
| task1500 | 789 | 48 | Moderate | Moderate | Cheap | Carringtons |
| task1500 | 789 | 39 | Moderate | Moderate | Cheap | good |
| task1500 | 42 | 3 | Cheap | Cheap | Don't care | Don't Care |
| task1500 | 42 | 27 | Cheap | Cheap | Don't care | Don't Care |

### task576

| task | seed | idx | gold | pred_sddr_ce | pred_sddr_replay | pred_r_ce |
|---|---:|---:|---|---|---|---|
| task576 | 456 | 38 | In 1931, Canada achieved near total independence with Statue of Westminster 1931, and became completely independent when the Canada Act 1982 removed the last remaining ties of legall dependence on the PArliment of the United Kingdom | In 1931, Canada achieved near total independence with Statue of Westminster 1931, and became completely independent when the Canada Act 1982 removed the last remaining ties of legall dependence on the PArliment of the United Kingdom | I'm sorry i don't have that information. Can I help you with something else? | the etymology of the name of the country |
| task576 | 456 | 11 | Sure! I can tell you in order to be eligible, applicants must have been born in Puerto Rico, born outside of Puerto Rico to a Puerto Rican- born parent, or be an American citizen with at least one year of residence in Puerto Rico in regard to Puerto Rico history. | Sure! I can tell you in order to be eligible, applicants must have been born in Puerto Rico, born outside of Puerto Rico to a Puerto Rican- born parent, or be an American citizen with at least one year of residence in Puerto Rico in regard to Puerto Rico history. | Sure! | Sure! I can tell you in order to be eligible, applicants must have been born in Puerto Rico, born outside of Puerto Rico to a Puerto Rican- born parent, or be an American citizen with at least one year of residence in Puerto Rico in regard to Puerto Rico history. |
| task576 | 789 | 2 | In Kazakhstan, Islam is the largest religion. The second largest is Orthodox Christianity. | In Kazakhstan, Islam is the largest religion. The second largest is Orthodox Christianity. | Islam | Islam |
| task576 | 789 | 9 | Punjabi, Nepali, Kinnauri and Kashmir are the other languages spoken. | Punjabi, Nepali, Kinnauri and Kashmir are the other languages spoken. | Punjabi | The flora of the state includes oak, pine, deodar, cedar, fir, spruce, birch, beech, walnut, and maple. |
| task576 | 42 | 15 | The primary multimedia company in Liechtenstein is ManaMedia, located in Vaduz. | The primary multimedia company in Liechtenstein is ManaMedia, located in Vaduz. | The government of Liechtenstein is a constitutional monarchy. | The government of Liechtenstein is a constitutional monarchy with a parliamentary system. |
| task576 | 42 | 17 | Today, the Cornish economy depends heavily on its tourist industry, which makes up around a quarter of the country. | Today, the Cornish economy depends heavily on its tourist industry, which makes up around a quarter of the country. | So tourism is important there. Could you tell me one final economy fact before we move on to names and emblems? | Yes |

### task298

| task | seed | idx | gold | pred_sddr_ce | pred_sddr_replay | pred_r_ce |
|---|---:|---:|---|---|---|---|
| task298 | 456 | 17 | No | No | Yes | No |
| task298 | 456 | 20 | No | No | Yes | No |
| task298 | 789 | 4 | Yes | Yes | No | Yes |
| task298 | 789 | 29 | Yes | Yes | No | No |
| task298 | 42 | 10 | No | No | Yes | No |
| task298 | 42 | 46 | No | No | Yes | No |
