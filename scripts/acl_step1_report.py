"""Prepare a read-only human review after the train-monitor ranking has been frozen."""
from __future__ import annotations

import json
import os
from pathlib import Path
import statistics as stats

from scripts.acl_plan import CALIBRATION, OURS, SEEDS, STREAMS, WEIGHTS
from scripts.acl_review import calibration_review, read, review_screen
from scripts.v4_review import digest

TITLES = dict(instrdialog="InstrDialog", instrdialogpp="InstrDialog++")
LABELS = dict(u_ce="U + CE", sddr_ce="SDDR + CE", sddr_vanilla="Vanilla OPSD",
              sddr_replay="Replay-only λ=0.2")


def describe(values):
    return dict(mean=stats.mean(values), sd=stats.stdev(values),
                by_seed=dict(zip(map(str, SEEDS), values, strict=True)))


def paired(values, ref):
    diff = [round(x - y, 12) for x, y in zip(values, ref, strict=True)]
    return dict(**describe(diff), wins=sum(x > 0 for x in diff), ties=diff.count(0))


def values(summary, stream, field, method=OURS):
    rows = summary["measurements"][f"{method}/{stream}"]
    return [rows[str(seed)][field] for seed in SEEDS]


def gates(summary, stream):
    cells = {}
    for seed in SEEDS:
        row = summary["gates"][f"{OURS}/{stream}/{seed}"]
        cells[str(seed)] = {key: row[key] for key in ("effective", "sampled", "survival", "passes",
                                                     "zero_effective_after_first", "post_first_stages")}
    effective = sum(r["effective"] for r in cells.values())
    sampled = sum(r["sampled"] for r in cells.values())
    return dict(by_seed=cells, sampled=sampled, effective=effective,
                survival=effective / sampled if sampled else None,
                below_threshold=[k for k, v in cells.items() if not v["passes"]])


def summarize(review, summaries):
    initial = summaries[.2]
    chosen = review["recommended_lambda"]
    report = dict(review_digest=review["review_digest"], recommended_lambda=chosen,
                  seeds=list(SEEDS), reference_lambda=.2, calibration_runs=12,
                  recommendation_source=review["selection"], streams={})
    for stream in STREAMS:
        previous = values(initial, stream, "learning_accuracy")
        outcomes = {}
        for weight in WEIGHTS:
            summary = summaries[weight]
            monitor = review["candidates"][str(weight)]["by_seed"]
            learn = values(summary, stream, "learning_accuracy")
            outcomes[str(weight)] = dict(
                monitor=describe([monitor[f"{stream}/{s}"] for s in SEEDS]),
                gate=gates(summary, stream), learning_accuracy=describe(learn),
                learning_delta_vs_02=paired(learn, previous),
                total_training_seconds=describe(values(summary, stream, "total_training_seconds")),
                rollout_sampled_examples=describe(values(summary, stream, "rollout_sampled_examples")))
        accuracy = values(summaries[chosen], stream, "seen_avg_score")
        controls = {}
        for method in LABELS:
            if method == OURS and chosen == .2:
                continue
            ctrl = values(initial, stream, "seen_avg_score", method)
            old = values(initial, stream, "seen_avg_score")
            controls[method] = dict(control=describe(ctrl), delta=paired(accuracy, ctrl),
                                    reference_delta=paired(old, ctrl))
        report["streams"][stream] = dict(candidates=outcomes, recommended_acc=describe(accuracy),
                                         comparisons=controls)
    return report


def percent(x):
    return "—" if x is None else f"{x:.2%}"


def render(report, review):
    chosen = report["recommended_lambda"]
    lines = ["# ACL Main · Step 1 校准结果", "",
             f"完成 12/12 次新运行。训练监控集推荐 **λ = {chosen:g}**。本次导出不放行后续实验。", "",
             "## 训练监控集推荐", "",
             "λ=0.2 复用 Stage 1 的 6 次仅回放运行。三档均采用相同的 5 条训练监控样本和相同划分。"
             "监控集也参与回放调度。先计算终局各任务准确率，再对任务、种子和任务流逐层等权平均。"
             "同分取较小 λ。推荐结果先写入 [校准审核记录](calibration_review.json)，随后生成下方正式评测对比。", "",
             "| λ | InstrDialog | InstrDialog++ | 两流等权平均 |", "|---:|---:|---:|---:|"]
    for k, r in review["candidates"].items():
        lines.append(f"| {k} | {percent(r['by_stream']['instrdialog'])} | "
                     f"{percent(r['by_stream']['instrdialogpp'])} | {percent(r['mean'])} |")
    lines += ["", "## 推荐值与同种子对照", "",
              "Acc 按终局严格匹配的任务宏平均计算。按 456、789、42 顺序列出推荐值减对照的差，单位为百分点。"
              "三组配对仅作探索性比较。其余新增候选的终局 Acc 暂不展示。", "",
              "| 任务流 | 推荐值 Acc ± SD | 对照 | 对照 Acc | 456 | 789 | 42 | 平均差 | 胜数 |",
              "|---|---:|---|---:|---:|---:|---:|---:|---:|"]
    for stream, row in report["streams"].items():
        acc = row["recommended_acc"]
        for name, cmp in row["comparisons"].items():
            d = cmp["delta"]
            diffs = " | ".join(f"{x*100:+.2f}" for x in d["by_seed"].values())
            lines.append(f"| {TITLES[stream]} | {percent(acc['mean'])} ± {percent(acc['sd'])} | "
                         f"{LABELS[name]} | {percent(cmp['control']['mean'])} | {diffs} | "
                         f"{100*d['mean']:+.2f} | {d['wins']}/3 |")
    lines += ["", "## 门控与新任务习得", "",
              "存活率按三个种子的有效蒸馏数之和除以采样数之和。Learn 为对角线均值，报告均值 ± 样本标准差。"
              "ΔLearn 为相对 λ=0.2 的百分点变化。训练秒数不含正式评测。", "",
              "| 任务流 | λ | 有效 / 采样 | 存活率 | Learn ± SD | ΔLearn | 平均训练秒数 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for stream, row in report["streams"].items():
        for name, entry in row["candidates"].items():
            gate, learn = entry["gate"], entry["learning_accuracy"]
            lines.append(f"| {TITLES[stream]} | {name} | {gate['effective']} / {gate['sampled']} | "
                         f"{percent(gate['survival'])} | {percent(learn['mean'])} ± {percent(learn['sd'])} | "
                         f"{entry['learning_delta_vs_02']['mean']*100:+.2f} | "
                         f"{entry['total_training_seconds']['mean']:.1f} |")
    lines += ["", "[逐种子明细](summary.json) · [已注册实验计划](../plan.json) · "
              "[Stage 1 对照](../../stage1/README.md)", ""]
    return "\n".join(lines)


def main():
    stage1 = Path(os.environ["OPD_RUN_ROOT"]).resolve()
    root = Path(os.environ["ACL_ROOT"]).resolve() / "runs/acl_main"
    review = read(root / "calibration_review.json")
    decision = read(root / "screen_decision.json")
    if review_screen(stage1, read(root / "plan.json"), decision["stage1_summary"]) != decision:
        raise ValueError("Stage 1 decision changed")
    if calibration_review(stage1, root, decision) != review:
        raise ValueError("Evidence differs from the frozen monitor review")
    summaries = {.2: read(stage1 / "summary.json")}
    for group, weight in CALIBRATION.items():
        summary = read(root / group / "summary.json")
        if digest(summary) != review["calibration_summaries"][group] or summary["completed"] != 6:
            raise ValueError("Incomplete or altered calibration group")
        summaries[weight] = summary
    report = summarize(review, summaries)
    out = root / "calibration_export"
    out.mkdir(exist_ok=True)
    files = {"calibration_review.json": (root / "calibration_review.json").read_bytes(),
             "summary.json": (json.dumps(report, indent=2, allow_nan=False) + "\n").encode(),
             "README.md": render(report, review).encode()}
    for name, raw in files.items():
        path = out / name
        if path.exists() and path.read_bytes() != raw:
            raise ValueError(f"Different review already exported at {name}")
        path.write_bytes(raw)
    print(render(report, review))


if __name__ == "__main__":
    main()
