"""Review the two pilots and require an explicit scope choice after the 36-run screen."""
import hashlib
import json
import math
from pathlib import Path
import statistics

from scripts import run_v31_queue as engine

SCOPES = ("sddr_replay", "sddr_current_replay")
MIN_SURVIVAL = 0.30


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def gate_counts(training):
    tasks = []
    for index, row in enumerate(training):
        sampled, effective = row["rollout_sampled_examples"], row["opsd_effective_examples"]
        if not 0 <= effective <= sampled:
            raise ValueError("Invalid number of surviving rollouts")
        tasks.append(dict(segment_id=index, sampled=sampled, effective=effective,
                          survival=effective / sampled if sampled else None))
    sampled = sum(r["sampled"] for r in tasks)
    effective = sum(r["effective"] for r in tasks)
    rate = effective / sampled if sampled else None
    return dict(sampled=sampled, effective=effective, survival=rate,
                passes=rate is not None and rate >= MIN_SURVIVAL,
                no_sample_stages=sum(r["sampled"] == 0 for r in tasks),
                zero_effective_after_first=sum(r["effective"] == 0 for r in tasks[1:]),
                post_first_stages=max(0, len(tasks) - 1), by_stage=tasks)


def pilot_review(root, entries, statuses):
    pilot = entries[:2]
    if len(pilot) != 2 or {e["stream"] for e in pilot} != {"instrdialog", "instrdialogpp"} or any(
            e["method_id"] != "sddr_replay" or e["seed"] != 456 for e in pilot):
        raise RuntimeError("First two runs must be the paired replay-only pilots")
    rows = {}
    for e in pilot:
        status = statuses[e["run_id"]]
        if status["status"] != "completed":
            rows[e["stream"]] = {"status": status["status"]}
            continue
        run = Path(status["result_dir"])
        training = [json.loads((run / f"segment_{i:03d}/train_metrics.json").read_text())
                    for i in range(len(e["counts"]))]
        rows[e["stream"]] = dict(status="completed", run_id=e["run_id"], **gate_counts(training))
    complete = all(r["status"] == "completed" for r in rows.values())
    passed = complete and all(r["passes"] for r in rows.values())
    report = dict(streams=rows, complete=complete, minimum=MIN_SURVIVAL,
                  decision="continue" if passed else "low_survival" if complete else "incomplete",
                  registration=digest(pilot))
    engine.atomic_json(root / "pilot_review.json", report)
    return report


def enforce_pilot(root, entries, statuses, override=None):
    review = pilot_review(root, entries, statuses)
    if review["decision"] == "continue":
        return
    if review["complete"] and override == digest(review):
        engine.atomic_json(root / "pilot_override.json", {"review_digest": override, "time": engine.now()})
        return
    raise RuntimeError(f"Stage 1 stopped before run 3 ({review['decision']}). "
                       f"Inspect pilot_review.json. Review ID {digest(review)}")


def decision(summary):
    winners, checks = [], {}
    for name in SCOPES:
        subset = {k: r["passes"] for k, r in summary["gates"].items() if k.startswith(name + "/")}
        checks[name] = dict(runs=len(subset), below_threshold=[k for k, v in subset.items() if not v])
        if (len(subset) == 6 and summary["completed"] == 36
                and summary["comparisons"][name]["beats_both_on_both_streams"] is True):
            winners.append(name)
    return dict(complete=summary["completed"] == 36, eligible=winners, checks=checks,
                minimum_survival=MIN_SURVIVAL, requires_manual_approval=True)


def approve(summary, winner, review_sha):
    if not review_sha or digest(summary) != review_sha:
        raise ValueError("Explicit approval must match the exact stage-1 summary")
    outcome = decision(summary)
    if not outcome["complete"] or winner not in outcome["eligible"]:
        raise ValueError("Need 36 valid results and a single scope beating both controls on both streams")


def distribution(values):
    v = sorted(float(x) for x in values if x is not None)
    if not all(math.isfinite(x) for x in v):
        raise ValueError("Non-finite mechanism evidence")
    if not v:
        return {"n": 0}
    return {"n": len(v), "mean": statistics.fmean(v), "median": statistics.median(v),
            "p10": v[round((len(v)-1)*.1)], "p90": v[round((len(v)-1)*.9)]}


def mechanisms(training):
    probes = [r for t in training for r in t["diagnostics"]["gradient_probes"]]
    result = {key: distribution(r[key] for r in probes) for key in ("cosine", "ce_gnorm", "opsd_gnorm")}
    n = result["cosine"]["n"]
    result["grad_cos_neg_frac"] = (sum(r["cosine"] is not None and r["cosine"] < 0 for r in probes) / n
                                   if n else None)
    for source in ("current", "compatible_replay", "incompatible_replay"):
        groups = [row["diagnostics"]["by_source"][source] for row in training]
        samples = [r for group in groups for r in group["samples"]]
        result[source] = {
            "presented": sum(g["n_presented"] for g in groups),
            "effective": sum(g["n_effective"] for g in groups),
            **{key: distribution(r[key] for r in samples)
               for key in ("jsd", "teacher_entropy", "student_entropy")},
        }
    return result


def write_review(root, summary):
    """Generate a compact human-readable report alongside the machine-readable audit."""
    outcome = decision(summary)
    engine.atomic_json(root / "stage1_review.json", dict(**outcome, summary_digest=digest(summary)))
    lines = [f"# Stage 1 · 已完成 {summary['completed']}/36", "",
             "Stage 2 等待人工确认。未完成三种子的配置暂不报告均值。", "",
             "| 方法与任务流 | 终局准确率 | 样本标准差 | Learning | BWT |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for name, fields in sorted(summary["complete"].items()):
        acc = fields["seen_avg_score"]
        lines.append(f"| {name} | {acc['mean']:.4f} | {acc['sd']:.4f} | "
                     f"{fields['learning_accuracy']['mean']:.4f} | {fields['bwt']['mean']:.4f} |")
    lines.extend(["", "## 门控存活率", "",
                  "| 方法 / 任务流 / 种子 | 有效 / 采样 | 存活率 | 首段后零有效任务数 |",
                  "| --- | ---: | ---: | ---: |"])
    for key, counts in sorted(summary["gates"].items()):
        ratio = "未采样" if not counts["sampled"] else f"{counts['survival']:.1%}"
        if not counts["passes"]:
            ratio += " ⚠"
        lines.append(f"| {key} | {counts['effective']} / {counts['sampled']} | {ratio} | "
                     f"{counts['zero_effective_after_first']} / {counts['post_first_stages']} |")
    lines.extend(["", "## 三种子配对结果", ""])
    for name in SCOPES:
        result = summary["comparisons"][name]
        verdict = {True: "两条流均胜过两项 CE 对照", False: "未同时胜出", None: "等待完整配对"}
        lines.append(f"- {name}　{verdict[result['beats_both_on_both_streams']]}")
        for pair, row in sorted(result["paired"].items()):
            lines.append(f"  - {pair}　平均差值 {row['mean_delta']:+.4f}，胜 {row['wins']}/3")
    tmp = root / "stage1_report.tmp"
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(root / "stage1_report.md")
