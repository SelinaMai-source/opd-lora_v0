"""Frozen-state JRD interventions and leave-one-probe-out diagnostics.

All planning uses training evidence up to the previous stage. Test accuracy is
joined only to the retrospective recovery table, after all decisions are checked.
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from statistics import fmean

from methods.jrd import METHODS, donors, plan, validate_change
from methods.v7_monitor import advance, contributions
from scripts.v6.report import _csv, _write, read
from scripts.v7.protocol import CORE, OPTIONAL


def _expect(test, message):
    if not test:
        raise ValueError(message)


def _rate(num, den):
    return num / den if den else None


def _string(values):
    return "|".join(map(str, values))


def _replan(seed, i, method, record, values):
    return plan(seed, i, method, record["initial"], values, record["external"])


def _check_stage(seed, i, method, train, values, memory):
    log = train["replay_log"]
    record = log["jrd"]
    initial, final = record["initial"], record["final"]
    outside = set(memory) - {x["source"] for x in initial}
    _expect(values == record["scores"] and values.keys() == memory.keys(), "Stale monitor scores")
    _expect(set(record["external"]) == {str(x["position"]) for x in donors(seed, i, initial)},
            "Missing frozen candidate pools")
    for pool in record["external"].values():
        _expect(pool.keys() <= outside, "External candidate already covered or not historical")
        for source, indices in pool.items():
            _expect(indices and sorted(set(indices)) == indices
                    and all(0 <= k < len(memory[source][1]) for k in indices), "Invalid memory indices")
    decisions = {m: _replan(seed, i, m, record, values) for m in METHODS}
    actual = decisions[method]
    _expect(all(record[k] == v for k, v in actual.items()), "Logged plan differs from frozen decision")
    swap, joint, local, random = (decisions[k] for k in ("CE-Swap", "Joint", "Local", "Random-Swap"))
    _expect(all(swap[k] == joint[k] for k in joint if k not in {"selected", "targets", "actual_gain"})
            and swap["selected"] == local["selected"] and swap["targets"] == local["targets"],
            "CE-Swap and Joint disagree on frozen CE plan")
    _expect(joint["exchanged"] == random["exchanged"] and joint["donor"] == random["donor"]
            and joint["top"] == random["top"], "Random-Swap has a different trigger")
    if joint["exchanged"]:
        _expect(joint["selected"] == [local["selected"][0], joint["donor"]]
                and joint["targets"] == [local["top"][0], joint["incoming"]]
                and joint["actual_gain"] == joint["gain"] and joint["gain"] > 1e-12,
                "Incorrect frozen transfer of the second slot")
    for rows in (initial, final):
        _expect([r["position"] for r in rows] == log["replay_insertion_positions"], "Replay position drift")
        for row in rows:
            stage, ids = memory[row["source"]]
            _expect(row["stage"] == stage and row["sha256"] in ids, "Replay provenance error")
    validate_change(initial, final, actual, log["sddr_effective_task_cap"])
    if actual["exchanged"]:
        donor = next(r for r in final if r["position"] == actual["donor"])
        sha = memory[actual["incoming"]][1][actual["memory_index"]]
        _expect(donor["source"] == actual["incoming"] and donor["sha256"] == sha,
                "Incorrect memory example at donor")
    _expect({j for j, flag in enumerate(train["v7_selected"]) if flag} == set(actual["selected"])
            == {p["position"] for p in train["v7_prefixes"]}, "Wrong actual distillation targets")
    for row in final:
        j = row["position"]
        for field, key in (("sha256", "sample_sha256"), ("length", "lengths"),
                           ("reference", "reference_indices"), ("encoding", "encoding_sha256"),
                           ("eligible", "eligible")):
            _expect(row[field] == train["v7_"+key][j], "Stale encoded slot")
    return decisions


def _stages(folder, method, seed):
    memory, state = {}, {}
    for i in range(38):
        train = read(folder / f"segment_{i:03d}/train_metrics.json")
        source = str(train["holdout_audit"]["original_segment_id"])
        _expect(source not in memory and train["replay_log"]["segment_id"] == i, "Stage identity drift")
        orig = {sid: src for src, (sid, _) in memory.items()}
        losses = {orig[k]: v for k, v in contributions(state).items()}
        instant = {orig[k]: v for k, v in contributions(state, instant=True).items()}
        decisions = _check_stage(seed, i, method, train,
                                 {s: fmean(v.values()) for s, v in losses.items()}, memory)
        probes = {int(k): v for k, v in train["v7_probes"].items()}
        _expect(all(len(v) == 5 for v in probes.values()), "Expected five training probes per task")
        # Only advance after the pre-stage action has been re-derived.
        advance(state, probes)
        memory[source] = (i, train["replay_log"]["memory_ids"])
        yield i, train, decisions, losses, instant, probes


def verify_plans(folder: Path, method: str, seed: int):
    """Validate all measured plans and the same-state controls before promotion."""
    return sum(1 for _ in _stages(Path(folder), "C+" if method == "Cplus" else method, seed))


def _loo(seed, i, record, losses, base):
    """Omit one identity from one source's entire trajectory.

    Each contribution depends only on that identity's baseline and recent
    snapshots. Removing its contribution before the source mean is therefore
    exactly equivalent to deleting all its observations and recomputing.
    """
    pool = {src: fmean(v.values()) for src, v in losses.items()}
    trigger = replacement = both = switched = top = ordered = influenced = n = 0
    for src, scores in losses.items():
        for omit in scores:
            altered = dict(pool)
            altered[src] = fmean(v for k, v in scores.items() if k != omit)
            new = _replan(seed, i, "Joint", record, altered)
            changed = new["exchanged"] != base["exchanged"]
            different = new["incoming"] != base["incoming"]
            changed_top = set(new["top"]) != set(base["top"])
            trigger += changed
            replacement += different
            top += changed_top
            ordered += new["top"] != base["top"]
            if base["exchanged"] and new["exchanged"]:
                both += 1
                switched += different
            influenced += changed or different or changed_top
            n += 1
    return dict(trials=n, trigger_changes=trigger, incoming_changes=replacement,
                top2_changes=top, ordered_top2_changes=ordered,
                trigger_stability=_rate(n-trigger, n), replacement_stability=_rate(n-replacement, n),
                both_triggered=both, switched_source=switched, conditional_stability=_rate(both-switched, both),
                affected_deletions=influenced, affected_fraction=_rate(influenced, n),
                any_influence=int(influenced > 0))


def _summaries(tag, train, decisions, losses, instant):
    i, seed = tag["task_index"], tag["seed"]
    r = train["replay_log"]["jrd"]
    j, rand = decisions["Joint"], decisions["Random-Swap"]
    current = _replan(seed, i, "Joint", r, {k: fmean(v.values()) for k, v in instant.items()})
    present = {x["source"] for x in r["initial"]}
    positive = {k for k, v in r["scores"].items() if v > 0}
    base = sum(r["scores"][src] for src in j["top"])
    exchange = dict(**tag, history=i, initial_sources=len(present), outside=i-len(present),
                    final_sources=len({x["source"] for x in r["final"]}),
                    positive=len(positive), positive_outside=len(positive-present),
                    initial_score=base, best_score=base+j["gain"], opportunity=int(j["opportunity"]),
                    optimal_gain=j["gain"], exchanged=int(r["exchanged"]), actual_gain=r["actual_gain"],
                    donor=j["donor"], candidate=j["external_best"], incoming=r["incoming"],
                    targets=_string(r["targets"]), selected=_string(r["selected"]))
    shadow = dict(**tag, original_top=_string(j["top"]), local=_string(decisions["Local"]["selected"]),
                  ce_swap=_string(decisions["CE-Swap"]["selected"]), joint=_string(j["selected"]),
                  random_swap=_string(rand["selected"]), donor=j["donor"], same_ce_plan=1,
                  joint_incoming=j["incoming"], joint_memory_index=j["memory_index"],
                  random_incoming=rand["incoming"], random_diff=int(rand["incoming"] != j["incoming"]),
                  instant_top=_string(current["top"]), instant_incoming=current["incoming"],
                  top2_overlap=_rate(len(set(j["top"]) & set(current["top"])), len(j["top"])),
                  trigger_agree=int(j["exchanged"] == current["exchanged"]),
                  incoming_agree=int(j["incoming"] == current["incoming"]),
                  targets_agree=int(set(j["targets"]) == set(current["targets"])))
    sensitivity = dict(**tag, **_loo(seed, i, r, losses, j),
                       **{"instant_"+k: v for k, v in _loo(seed, i, r, instant, current).items()})
    return exchange, shadow, sensitivity


RECOVERY = ("run_id", "method", "seed", "task_index", "incoming", "source_stage", "attempted",
            "effective_js", "positive_probes", "recovered_post", "recovered_next", "recovered_ever",
            "recovered_final", "initial", "before", "post", "next", "later_mean", "last", "final_acc")


def _recovery(tag, train, losses, snapshots, accuracy):
    r = train["replay_log"]["jrd"]
    source = r["incoming"]
    i, pos = tag["task_index"], r["donor"]
    sid = next(x["stage"] for x in r["final"] if x["position"] == pos)
    history = [frame[sid] for frame in snapshots[sid:]]
    baseline = history[0]
    deficit = {k for k, value in losses[source].items() if value > 0}
    scores = [fmean(record.values()) for record in history]
    t = i-sid
    restored = [{k for k in deficit if record[k] >= baseline[k]} for record in history[t:]]
    return dict(**tag, incoming=source, source_stage=sid, attempted=int(train["v7_selected"][pos]),
                effective_js=int(train["v7_effective"][pos]), positive_probes=len(deficit),
                recovered_post=len(restored[0]), recovered_next=len(restored[1]) if len(restored)>1 else None,
                recovered_ever=len(set.union(*restored)), recovered_final=len(restored[-1]),
                initial=scores[0], before=scores[t-1], post=scores[t],
                next=scores[t+1] if t+1 < len(scores) else None,
                later_mean=fmean(scores[t+2:]) if t+2 < len(scores) else None, last=scores[-1],
                final_acc=accuracy[sid])


def _percent(a, b):
    return f"{a/b:.1%}" if b else "—"


def _report(exchange, shadow, sensitivity, recovery):
    methods = [m for m in METHODS if any(r["method"] == m for r in exchange)]

    def rows(table, method):
        return [r for r in table if r["task_index"] and r["method"] == method]

    def total(table, key):
        return sum(r[key] for r in table)

    lines = ["# 固定状态下的回放与蒸馏诊断", "",
             "每行按真实训练方法汇总。阶段从 0 编号，下表排除没有历史来源的阶段 0。"
             "所有决策均使用该阶段之前的训练监控记录。来源 ID 是打乱前的任务编号。"
             "训练轨迹之间的输入状态可能不同。下文的固定状态重算只比较决策，不产生准确率。", "",
             "## 候选覆盖与实际干预", "",
             "来源覆盖率分母为历史来源与阶段的组合数。名单外遗忘比例只在持续遗忘分数为正的组合中计算。"
             "机会遵循严格触发条件。代理增益为蒸馏目标得分之和相对原名单前两名的差值，按全部有历史阶段平均。"
             "C+ 没有蒸馏，实际转移增益记为 0。", "",
             "| 轨迹 | 阶段 | 来源覆盖率 | 名单外遗忘比例 | 全零阶段 | 机会 | 真实交换 | 交换率 | 最佳代理增益 | 实际代理增益 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for m in methods:
        x = rows(exchange, m)
        lines.append(f"| {m} | {len(x)} | {_percent(total(x,'initial_sources'),total(x,'history'))} | "
                     f"{_percent(total(x,'positive_outside'),total(x,'positive'))} | "
                     f"{sum(not r['positive'] for r in x)} | {total(x,'opportunity')} | {total(x,'exchanged')} | "
                     f"{_percent(total(x,'exchanged'), len(x))} | {fmean(r['optimal_gain'] for r in x):.5f} | "
                     f"{fmean(r['actual_gain'] for r in x):.5f} |")
    lines += ["", "## 同一状态下的计划", "",
              "每阶段重算全部方案并验证 CE-Swap 与 Joint 的换入来源、样本索引和替换位置一致。"
              "CE-Swap 保留 Local 的两个名额，Joint 交换时移动第二个名额。"
              "随机分歧只统计原应触发交换时随机来源与优先来源不同的比例。"
              "瞬时评分只使用最近一次监控。前二重叠率取交集大小除以有效名额数，忽略顺序与无名额阶段。"
              "来源一致率包含都未交换的阶段。", "",
              "| 轨迹 | 前二重叠 | 触发一致 | 换入来源一致 | 蒸馏集合一致 | 随机分歧 | 实际最常换入来源及次数 |",
              "|---|---:|---:|---:|---:|---:|---|"]
    for m in methods:
        sh = rows(shadow, m)
        freq = Counter(x["incoming"] for x in rows(exchange, m) if x["exchanged"])
        common = ", ".join(f"{s} ({n})" for s, n in freq.most_common(3)) or "—"
        overlap = [x["top2_overlap"] for x in sh if x["top2_overlap"] is not None]
        lines.append(f"| {m} | {_percent(sum(overlap),len(overlap))} | "
                     f"{_percent(total(sh,'trigger_agree'),len(sh))} | "
                     f"{_percent(total(sh,'incoming_agree'),len(sh))} | {_percent(total(sh,'targets_agree'),len(sh))} | "
                     f"{_percent(total(sh,'random_diff'),sum(r['joint_incoming'] is not None for r in sh))} | {common} |")
    lines += ["", "## 逐条删除监控样本", "",
              "在每条实际轨迹中固定初始名单、候选池、模型和随机键，重算 Joint。每次只从一个来源的完整监控轨迹删除一条身份。"
              "余下四条的逐例损失独立，故只需重新平均该来源的损失。触发稳定性和换入稳定性按全部删除试验汇总。"
              "条件稳定性仅比较删除前后均触发时的换入来源。敏感阶段指至少一次删除改变触发、换入来源或无序前二集合的阶段。"
              "另在 CSV 中报告有序前二变化和各阶段受影响试验比例。", "",
              "| 轨迹 | 评分 | 删除次数 | 触发稳定性 | 换入稳定性 | 条件稳定性 | 前二集合变化率 | 敏感阶段占比 |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for m in methods:
        sv = rows(sensitivity, m)
        for prefix, label in (("", "持续"), ("instant_", "瞬时")):
            def count(k):
                return total(sv, prefix+k)
            n = count("trials")
            both = count("both_triggered")
            lines.append(f"| {m} | {label} | {n} | {_percent(n-count('trigger_changes'),n)} | "
                         f"{_percent(n-count('incoming_changes'),n)} | {_percent(both-count('switched_source'),both)} | "
                         f"{_percent(count('top2_changes'),n)} | {_percent(count('any_influence'),len(sv))} |")
    lines += ["", "## 真实换入后的监控变化", "",
              "只看实际换入事件。恢复要求同一条正持续损失样本重新达到初学分数。统计单位为换入事件和样本的组合。"
              "同一来源可反复换入，早期换入有更多后续恢复机会。"
              "变化值按五条训练监控平均分计算，单位为百分点。下一阶段变化仅在有下一阶段时计算，均相对换入前。"
              "终局列为被换入任务的严格测试准确率，按事件平均。存在重复、选择和后续训练的影响，无法作因果解释。", "",
              "| 轨迹 | 换入 | 生成 | 有效 JS | 当段变化 | 下一段变化 | 终局变化 | 当段恢复率 | 曾恢复率 | 终局保持恢复率 | 终局测试 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for m in methods:
        ev = rows(recovery, m)
        if ev:
            def change(k):
                diffs = [r[k]-r["before"] for r in ev if r[k] is not None]
                return f"{100*fmean(diffs):+.2f}" if diffs else "—"
            n = total(ev, "positive_probes")
            lines.append(f"| {m} | {len(ev)} | {total(ev,'attempted')} | {total(ev,'effective_js')} | "
                         f"{change('post')} | {change('next')} | {change('last')} | "
                         f"{_percent(total(ev,'recovered_post'),n)} | {_percent(total(ev,'recovered_ever'),n)} | "
                         f"{_percent(total(ev,'recovered_final'),n)} | {fmean(r['final_acc'] for r in ev):.2%} |")
    if not recovery:
        lines.append("\n尚无可分析的换入事件。")
    lines += ["", "[逐阶段覆盖](exchange_diagnostics.csv) · [重算结果](shadow_decisions.csv) · "
              "[删除试验](monitor_sensitivity.csv) · [换入事件](recovery.csv)", ""]
    return "\n".join(lines)


def generate(root: Path, dest: Path):
    exchange, shadow, sensitivity, recovery = [], [], [], []
    for code, seed in CORE + OPTIONAL:
        folder = Path(root) / "runs" / f"v7_{code}_{seed}"
        if not (folder/"v7_complete.json").is_file():
            continue
        method = "C+" if code == "Cplus" else code
        snapshots, events = [], []
        for i, train, decisions, losses, instant, probes in _stages(folder, method, seed):
            tag = dict(run_id=folder.name, method=method, seed=seed, task_index=i)
            x, sh, sv = _summaries(tag, train, decisions, losses, instant)
            exchange.append(x)
            shadow.append(sh)
            sensitivity.append(sv)
            snapshots.append(probes)
            if x["exchanged"]:
                events.append((tag, train, losses))
        final = read(folder / "segment_037/eval_metrics.json")
        accuracy = {r["segment_id"]: r["accuracy"] for r in final["extra"]["per_segment_accuracy"]}
        _expect(set(accuracy) == set(range(38)), "Incomplete final task table")
        recovery.extend(_recovery(tag, t, losses, snapshots, accuracy) for tag, t, losses in events)
    _expect(exchange, "No verified complete runs")
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    _csv(dest/"exchange_diagnostics.csv", exchange)
    _csv(dest/"shadow_decisions.csv", shadow)
    _csv(dest/"monitor_sensitivity.csv", sensitivity)
    _csv(dest/"recovery.csv", recovery, RECOVERY)
    _write(dest/"mechanisms.md", _report(exchange, shadow, sensitivity, recovery))
    return dict(stages=len(exchange), exchanges=len(recovery))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    print(generate(args.root, args.dest))
