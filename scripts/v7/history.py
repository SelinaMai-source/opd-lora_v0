"""Count historical candidate omissions and proxy opportunities using training logs only.

The v6 task-score files are used solely to verify the task *names*. This
module is never imported by training or used to set the method parameters.
"""
import argparse
from collections import defaultdict
import csv
import json
from math import isclose
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
V4 = ROOT / "results/v4/acl_main/order_b_diagnostics"
V6 = ROOT / "results/v6/phase1"


def _read(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _id(name):
    return name.split("_")[0]


def _stage(version, method, seed, stage, task, alloc, history):
    """Estimate source-level feasibility before stage, ignoring row eligibility."""
    if (len(history) != stage or not set(alloc) <= history.keys() or task in history
            or sum(alloc.values()) != 11 or min(alloc.values()) < 1):
        raise ValueError("Unexpected allocation or history")
    # Five strict-match scores are averaged by the old monitoring protocol.
    # Express them as counts first to avoid mistaking 0.2 for a near-tie.
    scores = {}
    for source, hist in history.items():
        if not hist or any(not 0 <= v <= 1 or not isclose(v * 5, round(v * 5)) for v in hist):
            raise ValueError("Unexpected aggregate training accuracy")
        scores[source] = max(0, round(hist[0] * 5) - round(max(hist[-2:]) * 5)) / 5
    omitted = set(history) - set(alloc)
    positive = {k for k, v in scores.items() if v > 0}
    local = sorted((scores[k] for k in alloc), reverse=True)
    donor = max(alloc.values()) >= 2
    external = max((scores[k] for k in omitted), default=None)
    gain = 0.
    if donor and len(local) >= 2 and omitted:
        gain = max(0., external - local[1])
    return dict(version=version, method=method, seed=seed, stage=stage, task=task,
                estimate="aggregate_proxy", history=len(history), covered=len(alloc), omitted=len(omitted),
                positive=len(positive), positive_omitted=len(positive & omitted),
                donor_possible=int(donor), local_top2=sum(local[:2]),
                local_second=local[1] if len(local) >= 2 else None,
                best_external=external, gain=gain, opportunity=int(gain > 1e-12),
                source_losses=json.dumps(scores, sort_keys=True, separators=(",", ":")))


def _v4():
    trajectories = defaultdict(lambda: defaultdict(dict))
    for row in _read(V4/"monitor_trajectory.csv"):
        if row["target_task"] == "all_seen_mean":
            continue
        series = trajectories[row["method"], row["seed"]][row["target_task"]]
        stage = int(row["stage_idx"])
        if stage in series:
            raise ValueError("Repeated historical observation")
        series[stage] = float(row["monitor_acc"])
    for row in _read(V4/"late_stage_replay_opsd.csv"):
        if row["row_type"] != "A_stage":
            continue
        method, seed, stage = row["method"], row["seed"], int(row["stage_idx"])
        hist = {}
        for name, obs in trajectories[method, seed].items():
            first = min(obs)
            if first < stage:
                hist[name] = [obs[t] for t in range(first, stage)]
        yield _stage("v4", method, seed, stage, row["stage_task"], json.loads(row["replay_task_counts"]), hist)


def _v6(private_root):
    names = defaultdict(dict)
    for row in _read(V6/"tasks.csv"):
        # No Learn, Acc or prediction columns enter the calculation.
        names[row["run_id"]][int(row["task_index"])] = _id(row["task"])
    groups = defaultdict(list)
    for row in _read(V6/"replay_diagnostics.csv"):
        groups[row["run_id"]].append(row)
    for run, rows in groups.items():
        hist = {}
        if len(rows) != 38 or len(set(names[run].values())) != 38:
            raise ValueError("Unexpected v6 tasks")
        for t, row in enumerate(sorted(rows, key=lambda r: int(r["task_index"]))):
            name = _id(row["task"])
            alloc = json.loads(row["allocation"])
            if int(row["task_index"]) != t or names[run][t] != name:
                raise ValueError("Unexpected task order")
            if t:
                yield _stage("v6", row["method"], row["seed"], t, name, alloc, hist)
            # Read only the training file, after calculating the pre-stage opportunity.
            train = json.loads((private_root/"runs"/run/f"segment_{t:03d}/train_metrics.json").read_text())
            monitor = train["holdout_audit"]["holdout_forgetting_by_segment"]
            local = train["replay_log"]["replay_task_counts"]
            if (train["eval_split_read_for_selection"] or train["holdout_in_train"] or train["holdout_in_memory"]
                    or train["holdout_n"] != 5 or _id(train["replay_log"]["segment_name"]) != name
                    or [v["segment_id"] for v in monitor] != list(range(t + 1))
                    or {names[run][int(sid)]: n for sid, n in local.items()} != alloc):
                raise ValueError(f"Inconsistent training evidence for {run}, stage {t}")
            hist[name] = []
            for obs in monitor:
                hist[names[run][obs["segment_id"]]].append(obs["accuracy"])


def export(private_root, dest):
    rows = [*_v4(), *_v6(private_root)]
    groups = defaultdict(list)
    for row in rows:
        groups[row["version"], row["method"], row["seed"]].append(row)
    if len(rows) != 60 + 15*37 or len(groups) != 21:
        raise ValueError("Missing historical cells")
    dest.mkdir(exist_ok=True, parents=True)
    with (dest/"historical_opportunities.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    lines = ["# 历史候选覆盖与交换机会", "",
             "这些数值仅描述 v4 与 v6 的历史轨迹。没有使用 v7 模型输出。", "",
             "## 估算口径", "",
             "旧日志只有每项任务五条训练监控样本的严格匹配均值。本文采用任务均值代理（aggregate proxy），"
             "用刚学完的均值减去最近两次均值中的较大者，再取正部。首次观测用初始均值补齐。"
             "这无法区分同一条样本持续答错与不同样本轮换答错，也无法重建生成任务的逐条 Token F1。", "",
             "每个阶段只使用此前的监控值，按已有回放名单的不同来源计覆盖。"
             "假定每个来源均有合法样本，名单中至少两个来源且存在重复槽位时，"
             "若名单外最高分超过名单内次高分则记一次交换机会。未核验槽位的编码长度或监督标签。"
             "表中的机会数仅用于评估可行性，未用于选参或训练。", "",
             "## 分组结果", "",
             "每个来源在不同阶段分别计数。遗漏为有历史记录但没有进入该阶段 CE 名单的来源。", "",
             "| 版本 | 方法 | 种子 | 阶段数 | 历史来源总数 | 已覆盖 | 遗漏 | 正损失 | 正损失且遗漏 | 交换机会 |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for (version, method, seed), group in groups.items():
        indices = range(28, 38) if version == "v4" else range(1, 38)
        if sorted(r["stage"] for r in group) != list(indices):
            raise ValueError("Incomplete historical trajectory")
        sums = [sum(r[k] for r in group) for k in
                ("history", "covered", "omitted", "positive", "positive_omitted", "opportunity")]
        lines.append(f"| {version} | {method} | {seed} | {len(group)} | " + " | ".join(map(str, sums)) + " |")
    prev = [r for r in rows if r["version"] == "v4"]
    plus = [r for r in rows if r["version"] == "v6" and r["method"] == "M+"]
    n = sum(r["history"] for r in plus)
    covered = sum(r["covered"] for r in plus)
    lines += ["", f"v4 两个方法三个种子最后十个阶段的机会数为 {sum(r['opportunity'] for r in prev)}/{len(prev)}。"
              f"v6 M+ 三个种子共覆盖 {covered}/{n}（{covered/n:.1%}），"
              f"{sum(r['opportunity'] for r in plus)}/{len(plus)} 个有历史的阶段出现代理交换机会。", "",
              "## 数据与复算", "",
              "v4 使用 Order B 的 monitor_trajectory.csv 与 late_stage_replay_opsd.csv。"
              "v6 使用 phase1 的 replay_diagnostics.csv 和 tasks.csv 中的任务名与序号，"
              "逐阶段监控均值来自本地训练日志。正式评测得分不参与计算。", "",
              "在具备 v6 私有记录的环境中执行 `python -B -m scripts.v7.history V6_PHASE1_ROOT`。"
              "[逐阶段数据](historical_opportunities.csv) 包含按来源记录的代理损失，可结合公开的名单重新计算差值。", ""]
    (dest/"historical_audit.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("private_root", type=Path)
    parser.add_argument("--dest", type=Path, default=ROOT/"results/v7/audit")
    args = parser.parse_args()
    export(args.private_root, args.dest)
