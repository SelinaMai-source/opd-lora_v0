"""Build the editorial review of the archived v7 experiment, using public counts.

The commentary applies to this frozen experiment only. Decision logic lives in
report.py. This module is never imported by the training controller.
"""
import argparse
import csv
import json
from collections import Counter
from fractions import Fraction
from pathlib import Path
from statistics import fmean

from scripts.artifacts import sha256
from scripts.v7.report import REPO, SEEDS, check, _table
from scripts.v7.verify_results import verify


def rows(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def influence(dest):
    task = {}
    for root, prefix in ((dest, ""), (REPO/"results/v6/phase1", "v6 ")):
        for r in rows(root/"tasks.csv"):
            k = prefix+r["method"], int(r["seed"]), int(r["task_index"])
            task[k] = Fraction(int(r["final_strict_correct"]), int(r["n_eval"]))
    for other in ("Local", "CE-Swap", "C+", "v6 M+"):
        delta = [[100*(task["Joint", s, i]-task[other, s, i]) for i in range(38)] for s in SEEDS]
        per_seed = [fmean(v) for v in delta]
        by_task = [sum(v)/len(v) for v in zip(*delta)]
        drop = [float((sum(by_task)-v)/37) for v in by_task]
        yield [other, *(f"{v:+.2f}" for v in per_seed), f"{fmean(per_seed):+.2f}",
               f"{fmean(v for s, v in zip(SEEDS, per_seed) if s != 42):+.2f}",
               f"[{min(drop):+.2f}, {max(drop):+.2f}]",
               "/".join(str(sum(test(v) for v in by_task))
                        for test in (lambda x: x > 0, lambda x: x == 0, lambda x: x < 0))]


def concentration(dest):
    replay = rows(dest/"replay_diagnostics.csv")
    for m in ("Local", "CE-Swap", "Joint"):
        stats = []
        for seed in SEEDS:
            counts = Counter()
            for r in replay:
                if r["method"] == m and int(r["seed"]) == seed:
                    counts.update(json.loads(r["js_allocation"]))
            n = sum(counts.values())
            stats.append((len(counts), 100*max(counts.values())/n,
                          n*n/sum(v*v for v in counts.values())))
        yield [m, *(f"{fmean(v):.2f}" for v in zip(*stats))]


def build(dest):
    decision = verify(dest)
    inventory = json.loads((dest/"inventory.json").read_text())
    check(decision["decision"] == inventory["decision"] and
          sha256(dest/"runs.csv") == "d23a61012614f808527e70a615279fc4224f434cbd82f918d134dbc28ff0f13e" and
          inventory["training_sha"] == "01ee8bbf79edeee4c318f42dbf2cf9e23809545f",
          "Editorial text applies only to the archived v7 Phase 1 outcome")
    groups = {**decision["methods"], **decision["references"]}
    order = ("C+", "Local", "CE-Swap", "Joint", "v6 M+")
    base = "../../results/v7/phase1"
    pair = decision["paired"]
    lines = [
        "# v7 JRD 实验复审",
        "",
        f'**{decision["decision"]}。建议保留 C+ 作为本设置的首选，冻结 JRD 开发。** '
        "在 Llama 3.1 8B Instruct、InstrDialog++ 顺序 B 的三个配对种子上，"
        "C+ 的终局准确率逐种子高于另外三组 v7 方法，平均训练时间也最短。"
        "v6 M+ 仍适合作为历史参照。当前结果不支持把 JRD 作为论文主方法。",
        "",
        f"[预注册](preregistration.md) · [方法与证明](method.md) · [完整结果]({base}/report.md) · "
        f"[两版对照]({base}/v6_vs_v7.md) · [机制审计]({base}/mechanisms.md) · [复现](reproduction.md)",
        "",
        "## 准确率与保留",
        "",
        "Acc、Learn 和 Hist 为百分数，BWT、平均正遗忘和 Tail4 为百分点。表中为三个种子的均值 ± 样本标准差。"
        "Tail4 越低越好。38 项任务共用训练轨迹，不能作为独立种子。",
        ""]
    keys = ("Acc", "Learn", "Hist", "BWT", "PositiveForgetting_pp", "Tail4_pp")
    def fmt(d, k):
        scale = 1 if k.endswith("_pp") else 100
        return f'{d[k]["mean"]*scale:.2f} ± {d[k]["sd"]*scale:.2f}'
    _table(lines, ["方法", "Acc", "Learn", "Hist", "BWT", "平均正遗忘", "Tail4"],
           ([m, *(fmt(groups[m], k) for k in keys)] for m in order))
    lines += ["Joint 的 Learn 通过了相对两个主对照的保护条件。历史任务终局分数和最差四项保留均下降。"
              "准确率和保留两条路线都未通过。相对 C+、v6 M+ 的均值保护和相对 C+ 的逐种子保护也未通过。"
              "因此未触发 Random-Swap，无法判断持续遗忘排序能否超过均匀随机交换。", "",
              "## 脆弱性与失败案例", "",
              "下表是 Joint 减对照的终局 Acc 差值，单位为百分点。去掉种子 42 或每次去掉一项任务仅用于事后影响分析。"
              "末列先在每个任务内合并三个种子的正确数差，再统计正、零、负任务数。", ""]
    _table(lines, ["对照", *map(str, SEEDS), "均值", "去掉 42", "逐一删任务的范围", "正/零/负"],
           influence(dest))
    worst = [r for r in rows(dest/"forgetting_metrics.csv")
             if r["method"] == "Joint" and r["seed"] == "42" and r["top_four"] == "True"]
    desc = "、".join(f'{r["task"].split("_")[0]} 下降 {float(r["PF_pp"]):.2f}' for r in worst)
    lines += [f'Joint 对 Local 的准确率胜数为 {pair["Joint-Local"]["wins"]}/3，'
              "均值方向受种子 42 影响。去掉这个种子后，Joint 相对 CE-Swap、C+ 和 v6 M+ 的均值仍然为负。"
              "逐一删除任一任务都无法使三种子差值翻正。", "",
              f"种子 42 的 Joint 遗忘最严重的四个任务分别为 {desc} 个百分点。"
              "这些任务在初学时已有较好的表现，后续阶段未能保留。", "",
              "## 交换和蒸馏的独立贡献", ""]
    ex = [r for r in rows(dest/"exchange_diagnostics.csv") if r["method"] == "Joint" and int(r["history"])]
    swaps = sum(int(r["exchanged"]) for r in ex)
    sh = [r for r in rows(dest/"shadow_decisions.csv") if r["method"] == "Joint" and int(r["task_index"])]
    sen = [r for r in rows(dest/"monitor_sensitivity.csv") if r["method"] == "Joint"]
    rec = [r for r in rows(dest/"recovery.csv") if r["method"] == "Joint"]
    def total(records, k):
        return sum(int(r[k]) for r in records)
    check(len(rec) == swaps == total(rec, "effective_js"), "incorrect realized transfer")
    lines += [f'Joint 的初始回放名单漏掉了 {total(ex,"positive_outside")/total(ex,"positive"):.1%} 的正持续损失来源与阶段组合。'
              f'在 {len(ex)} 个有历史的阶段中发生 {swaps} 次交换，换入的样本全部获得有效 JS。'
              f'每阶段平均实际代理增益为 {fmean(float(r["actual_gain"]) for r in ex):.5f}。'
              "因此候选覆盖缺口真实存在，算法也改变了训练，但代理目标的改善没有转化为整体保留收益。", "",
              "给定同一冻结状态，CE-Swap 与 Joint 的换入样本和位置一致，只有第二个蒸馏名额发生转移。"
              "在线训练中后续参数和监控状态会分化。两组的总体差值代表策略在闭环中的差异。"
              "单次调换名额对遗忘的因果效应还需另行检验。", "",
              "以下先在每次运行内汇总全程有效 JS 样本的来源频率，再取三种子均值。有效来源数是频率平方和的倒数。"
              "Joint 的 JS 分布更集中，值得记录为伴随现象。", ""]
    _table(lines, ["方法", "有 JS 的来源数", "最大来源份额 %", "全程 JS 有效来源数"], concentration(dest))
    lines += [f'在换入事件对应的 {total(rec,"positive_probes")} 个正持续损失探针记录中，'
              f'{total(rec,"recovered_ever")/total(rec,"positive_probes"):.1%} 曾回到初学分数，'
              f'{total(rec,"recovered_final")/total(rec,"positive_probes"):.1%} 在终局达到该水平。'
              "同一探针可能多次入选，入选时间和后续训练不同，不能据此估计因果效果。", "",
              "## 监控可靠性", "",
              f'沿 Joint 的实际轨迹逐条删除训练监控样本，共重算 {total(sen,"trials"):,} 次。'
              f'触发稳定率为 {1-total(sen,"trigger_changes")/total(sen,"trials"):.1%}，'
              f'换入稳定率为 {1-total(sen,"incoming_changes")/total(sen,"trials"):.1%}。'
              f'但 {total(sen,"any_influence")}/{len(ex)} 个有历史阶段至少存在一次删除能改变触发、换入或前二集合。'
              "随机删一条往往无影响，关键探针仍然可以改变决策。", "",
              f'持续与瞬时评分的触发一致率为 {total(sh,"trigger_agree")/len(sh):.1%}，'
              f'蒸馏集合一致率为 {total(sh,"targets_agree")/len(sh):.1%}。'
              f'随机交换与优先交换在冻结状态下有 {total(sh,"random_diff")}/{swaps} 次选入不同来源。'
              "这两项都是影子重算，没有训练效果值。当前证据无法认定持续评分优于瞬时评分或随机选择。", "",
              "## 计算成本", "",
              "生成、token 和有效 JS 按三个种子求和。时间取每次运行的均值，训练含监控，墙钟还包括加载、评测和导出。", ""]
    _table(lines, ["方法", "生成", "生成 token", "有效 JS", "训练秒", "墙钟秒"],
           ([m, *(round(groups[m][k]["mean"]*3) for k in ("rollouts","rollout_tokens","effective_js")),
             *(f'{groups[m][k]["mean"]:.2f}' for k in ("train_sec","wall_seconds"))] for m in order))
    ev = [r for r in rows(dest/"fallback_diagnostics.csv") if r["method"] == "Joint"]
    gold = [r for r in ev if r["mode"] == "gold"]
    lines += [f'Joint 的 {len(ev)} 次生成有 {len(gold)} 次转用参考前缀，'
              f'占 JS 位置的 {total(gold,"js_tokens")/total(ev,"js_tokens"):.1%}、'
              f'教师非填充 token 的 {total(gold,"teacher_tokens")/total(ev,"teacher_tokens"):.1%}。'
              f'其中 {sum(int(r["changed_non_eos"])>0 for r in gold)} 次改变了对齐的非 EOS 条件历史。'
              "没有独立计时回退路径。相对 v6 M+，Joint 减少生成次数，但生成 token 增多，平均训练略慢。"
              "墙钟的微小差异不足以支持加速主张。两版的回放样本随机流、资格及回退规则不同。", "",
              "## 论文边界与下一步", "",
              "适合报告的发现包括名单外持续损失的覆盖缺口、约束代理问题的解、实际换入与监督的可追踪性，"
              "以及局部代理改善和终局保留之间的偏离。不能主张 JRD 稳定提升准确率、降低严重遗忘、"
              "加快训练或具有跨模型泛化能力。三种子配对只能提供描述性证据。", "",
              "本轮至此停止。若以后单独授权，最小复核是固定同一随机流和预算，在另一个既有顺序上配对复测 C+ 与 M+，"
              "沿用三个种子，共六次。它检验简单对照的领先能否保持。无需为当前 JRD 结论扩大矩阵。", "",
              "## 图与复核记录", "",
              f"[精度与成本]({base}/figures/accuracy_cost.svg) · [逐种子对比]({base}/figures/paired_seeds.svg) · "
              f"[遗忘]({base}/figures/forgetting.svg) · [候选与交换]({base}/figures/coverage_exchange.svg) · "
              f"[蒸馏名额]({base}/figures/mechanisms.svg)", "",
              "发布复核将按任务统计正收益的判定改用整数正确数。task1607 在 Joint 对 Local 的三种子正确数差恰好抵消，"
              "初次浮点汇总把这项平局误计为胜出。训练提交、原始记录、主指标、预注册规则和决策均未改变。", "",
              f'[验证记录]({base}/validation_report.json) · [资产摘要]({base}/inventory.json) · '
              f'[训练提交](https://github.com/SelinaMai-source/opd-lora_v0/commit/{inventory["training_sha"]})', ""]
    return "\n".join(lines)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dest", type=Path, default=REPO/"results/v7/phase1")
    cli.add_argument("--out", type=Path, default=REPO/"docs/v7/final_review.md")
    args = cli.parse_args()
    args.out.write_text(build(args.dest), encoding="utf-8")
