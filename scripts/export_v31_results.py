"""Export v3.1 and separately tracked corrected v3c results from stage artifacts."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from math import isclose
from pathlib import Path
from statistics import mean, stdev

from core.continual_metrics import continual_metrics
from scripts.backfill_history import OLD_KEYS, NEW_KEYS, cells, write_csv
from scripts.run_v31_queue import expected_tasks
from scripts.v31_matrix import CURRENT_PROTOCOL, EVAL_PROTOCOL, FIXED_PROTOCOL, MAIN_SEEDS, EXTRA_SEEDS
from scripts.v3c_matrix import all_runs, parse_name

ROOT = Path(__file__).resolve().parents[1]
METRICS = OLD_KEYS + NEW_KEYS
CORE_METRICS = ("seen_avg_score", "forgetting", "historical_accuracy", "learning_accuracy", "bwt")
METRIC_LABELS = (
    "Seen-Avg Acc", "Seen-Avg Task-aware Acc", "Forgetting", "Task-aware Forgetting", "Token F1",
    "ROUGE-L", "BLEU", "LCS Overlap", "Current-Seg Acc", "Current-Seg Task-aware Acc", "Task-aware Score Mean",
    "Historical Accuracy", "Learning Accuracy", "BWT",
)
NAMES = dict(zip(METRICS, METRIC_LABELS))


def corrected_entries():
    for run_id in all_runs():
        row = parse_name(run_id)
        yield {
            "run_id": run_id, "stage": 0, "experiment_group": "v3c_corrected",
            "condition": f"{row['letter']}_{row['objective']}",
            "method_id": f"v3c_{row['letter']}_{row['objective']}",
            "stream": row["stream"], "seed": row["seed"], "target_rho": 0.2,
            "training_protocol_id": CURRENT_PROTOCOL, "evaluation_protocol_id": EVAL_PROTOCOL,
            "config": f"configs/{run_id}.yaml",
        }


def numeric_run(path, stream, *, task_count=None):
    stages = sorted(path.glob("segment_*/eval_metrics.json"))
    count = expected_tasks(stream) if task_count is None else task_count
    if len(stages) != count:
        raise ValueError(f"Expected {count} stages, found {len(stages)}")
    train, eval_rows, strict_matrix, aware_matrix, diag = [], [], {}, {}, {}
    for index, src in enumerate(stages):
        if src.parent.name != f"segment_{index:03d}":
            raise ValueError("Missing or reordered stage")
        payload = json.loads(src.read_text())
        extra = payload["extra"]
        ids = list(range(index + 1))
        strict = {k["segment_id"]: k["accuracy"] for k in extra["per_segment_accuracy"]}
        aware = {k["segment_id"]: k["task_aware_accuracy"] for k in extra["per_segment_task_aware_accuracy"]}
        if list(strict) != ids or list(aware) != ids or not isclose(strict[index], payload["current_score"], abs_tol=1e-12):
            raise ValueError(f"Malformed task matrix at stage {index}")
        strict_matrix[index], aware_matrix[index], diag[index] = strict, aware, strict[index]
        metrics = {key: payload.get(key, extra.get(key)) for key in OLD_KEYS}
        metrics.update(continual_metrics(strict, diag, ids))
        if not isclose(metrics["seen_avg_score"], mean(strict.values()), abs_tol=1e-12):
            raise ValueError(f"Stage {index} seen accuracy does not match its matrix")
        if not isclose(metrics["seen_avg_task_aware_score"], mean(aware.values()), abs_tol=1e-12):
            raise ValueError(f"Stage {index} task-aware accuracy does not match its matrix")
        task_counts = extra.get("task_counts")
        if task_counts is not None:
            for task in ids:
                item = task_counts[str(task)]
                if item["n"] <= 0 or not (
                    isclose(item["strict_correct"] / item["n"], strict[task], abs_tol=1e-12)
                    and isclose(item["task_aware_correct"] / item["n"], aware[task], abs_tol=1e-12)
                ):
                    raise ValueError(f"Per-task counts disagree with accuracy at stage {index}, task {task}")
        eval_rows.append({
            "stage": index, **metrics,
            "evaluation_seconds": payload.get("evaluation_seconds"), "peak_gpu_bytes": payload.get("peak_gpu_bytes"),
            "metric_libraries": extra.get("metric_libraries"), "task_counts": task_counts,
        })
        train_path = src.with_name("train_metrics.json")
        train_payload = json.loads(train_path.read_text()) if train_path.is_file() else {}
        replay = train_payload.get("replay_log", {})
        train.append({
            "stage": index,
            **{key: train_payload.get(key) for key in (
                "batches", "training_seconds", "rollout_completion_tokens", "num_total_tokens",
                "opsd_effective_examples", "opsd_skipped_long", "skipped_unsupervised", "optimizer",
                "saved_tensor_device",
            )},
            **{key: replay.get(key) for key in (
                "presentations", "n_replay_actual", "n_replay_target", "n_related", "n_degraded",
                "replacement_target", "replacement_actual", "replacement_fraction", "replay_repeated",
                "replay_unique_shortage", "memory_plan_sha256", "current_plan_sha256", "current_permutation_sha256",
                "memory_ids", "current_ids", "n_current", "n_unique", "fallback_count", "shortfall",
                "replay_source_segment_ids", "replay_example_sha256", "candidate_task_ids",
                "compatible_task_ids", "ranked_segment_ids", "candidate_cosine_scores",
                "related_source_segment_ids", "degraded_source_segment_ids", "replay_task_counts",
                "distinct_replayed_tasks", "replay_top_task_share", "replay_insertion_positions",
            )},
            "inscl_seconds": sum(
                v for k, v in train_payload.get("inscl_audit", {}).items() if k.endswith("_seconds")
            ) if "inscl_audit" in train_payload else None,
            "holdout_indices": train_payload.get("holdout_audit", {}).get("holdout_indices"),
        })
    final = {key: eval_rows[-1][key] for key in METRICS}
    if any(value is None for value in final.values()):
        raise ValueError("Final stage does not contain all fourteen metrics")
    manifest_path = path / "run_manifest.json"
    return {
        "final": final, "stages": eval_rows, "strict_matrix": strict_matrix, "task_aware_matrix": aware_matrix,
        "training": train, "run_manifest_sha256": (
            hashlib.sha256(manifest_path.read_bytes()).hexdigest() if manifest_path.is_file() else None
        ),
    }


def summarize(per_seed, seeds):
    groups = defaultdict(dict)
    for row in per_seed:
        if row["seed"] in seeds:
            key = (row["training_protocol_id"], row.get("evaluation_protocol_id", ""), row["method_id"], row["stream"])
            if row["seed"] in groups[key]:
                raise ValueError(f"Duplicate seed in {key}")
            groups[key][row["seed"]] = row
    result = []
    for (protocol, evaluation, method, stream), by_seed in sorted(groups.items()):
        n = sum(by_seed[seed]["metrics_status"] == "complete" for seed in seeds if seed in by_seed)
        record = {
            "training_protocol_id": protocol, "evaluation_protocol_id": evaluation, "method_id": method, "stream": stream,
            "n": n, "expected_n": len(seeds), "status": "complete" if n == len(seeds) else "incomplete",
        }
        for metric in METRICS:
            vals = [by_seed[s][metric] for s in seeds] if n == len(seeds) else []
            record[metric + "_mean"] = mean(vals) if vals else None
            record[metric + "_sd"] = stdev(vals) if vals else None
        result.append(record)
    return result


def contrasts(per_seed):
    groups = {(row["method_id"], row["stream"], row["seed"]): row for row in per_seed}
    contrasts = [
        ("pgdr_minus_random_ce", {"v3c_P_ce": 1, "v3c_R_ce": -1}),
        ("pgdr_minus_random_opsd", {"v3c_P_opsd": 1, "v3c_R_opsd": -1}),
        ("pgdr_minus_compat_opsd", {"v3c_P_opsd": 1, "v3c_U_opsd": -1}),
        ("pgdr_minus_compat_ce", {"v3c_P_ce": 1, "v3c_U_ce": -1}),
        ("factorial_interaction", {"v3c_P_opsd": 1, "v3c_P_ce": -1, "v3c_R_opsd": -1, "v3c_R_ce": 1}),
        ("matched_no_replay_opsd_effect", {"no_replay_ce_opsd": 1, "no_replay_ce": -1}),
    ]
    contrasts.extend((f"{m}_opsd_effect", {f"v3c_{m}_opsd": 1, f"v3c_{m}_ce": -1}) for m in "RUP")
    contrasts.extend((f"{method}_minus_dual", {method: 1, "v3c_P_opsd": -1}) for method in (
        "dual_replay_related_only_ce_opsd", "dual_replay_degraded_only_ce_opsd",
        "replay_perturbation_replace25_ce_opsd", "replay_perturbation_replace50_ce_opsd",
    ))
    contrasts.extend((f"fixed56_rho{rho}_pgdr_minus_random", {
        f"pgdr_rho{rho}_fixed56_ce_opsd": 1, f"random_rho{rho}_fixed56_ce_opsd": -1,
    }) for rho in (10, 20, 40))
    rows, summaries = [], []
    for name, terms in contrasts:
        for stream in ("instrdialog", "instrdialogpp"):
            seeds = MAIN_SEEDS + EXTRA_SEEDS if name.startswith("fixed56_rho20") else MAIN_SEEDS
            runs = []
            for seed in seeds:
                values = [groups.get((method, stream, seed)) for method in terms]
                protocols = {(value["training_protocol_id"], value.get("evaluation_protocol_id"))
                             for value in values if value}
                complete = len(protocols) == 1 and all(
                    value and value["metrics_status"] == "complete" for value in values
                )
                row = dict(contrast=name, stream=stream, seed=seed, status="complete" if complete else "incomplete",
                           protocols=sorted([list(x) for x in protocols]))

                for key in METRICS:
                    row[key] = sum(sign * value[key] for sign, value in zip(terms.values(), values)) if complete else None
                rows.append(row)
                runs.append(row)
            for size in ({3, 5} if len(seeds) == 5 else {3}):
                considered = runs[:size]
                n = sum(row["status"] == "complete" for row in considered)
                same_cohort = len({tuple(tuple(p) for p in row["protocols"]) for row in considered
                                   if row["status"] == "complete"}) == 1
                record = dict(contrast=name, stream=stream, expected_n=size, n=n, status="complete" if n == size and same_cohort else "incomplete")
                for key in METRICS:
                    vals = [row[key] for row in considered] if n == size and same_cohort else []
                    record[key + "_mean"] = mean(vals) if vals else None
                    record[key + "_sd"] = stdev(vals) if vals else None
                    favorable = [-v for v in vals] if "forgetting" in key else vals
                    for label, check in (("win", lambda v: v > 1e-12), ("tie", lambda v: abs(v) <= 1e-12),
                                         ("loss", lambda v: v < -1e-12)):
                        record[key + "_" + label] = sum(check(v) for v in favorable) if vals else None
                summaries.append(record)
    return rows, summaries


def safe_status(status_path):
    source = json.loads(status_path.read_text()) if status_path.is_file() else {}
    fields = ("git_sha", "data_sha256", "model_sha256", "effective_config_sha256", "start_time",
              "end_time", "resumed_checkpoint", "exit_code", "python_hash_seed", "packages",
              "gradient_checkpointing", "recovered_completion")
    public = {}
    for run_id, status in source.items():
        public[run_id] = {
            "status": status["status"], "stage": status["stage"],
            "attempts": [{key: t[key] for key in fields if key in t} for t in status.get("attempts", [])],
        }
        if "reason" in status:
            public[run_id]["diagnostic"] = "See local attempt log for the failure diagnostic."
    return source, public


def fmt(value):
    return f"{value:.3f}" if value is not None else "—"


def table(rows, columns, getter):
    return "\n".join([
        "| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |",
        *("| " + " | ".join(str(value) for value in getter(row)) + " |" for row in rows),
    ])


def summary_table(rows):
    return table(rows, ["Method", "Stream", "n", "Status", *METRIC_LABELS], lambda r: [
        r["method_id"], r["stream"], f"{r['n']}/{r['expected_n']}", r["status"],
        *(f"{r[k+'_mean']:.3f} ± {r[k+'_sd']:.3f}" if r[k+"_mean"] is not None else "—" for k in METRICS),
    ])


def old_display_rows():
    report = ROOT / "docs/ACL_v3_Corrected_Method_Results.md"
    display = {}
    for line in report.read_text().splitlines():
        if line.startswith("| v3c_matched_budget") and "run_id v3c_" in line:
            parts = cells(line)
            name = parts[-1].split("run_id ", 1)[1].split(";", 1)[0].strip()
            if len(parts) == 15 and name in all_runs():
                display[name] = parts[3:14]
    if len(display) != 36:
        raise ValueError("Expected 36 original v3c display records")
    return display


def aggregate(run_root, original_root, destination, reproduction_root=None):
    out = destination / "aggregate"
    out.mkdir(parents=True, exist_ok=True)
    resolved, public_state = safe_status(run_root / "status.json")
    records = list(corrected_entries()) + json.loads((ROOT / "experiments/v3_1/manifest.json").read_text())
    reproduction_root = reproduction_root or run_root / "v3c_reproduction"
    index = {}
    if (reproduction_root / "recovery_manifest.json").is_file():
        from scripts.export_v3c_reproduction import original_and_reproduction
        from scripts.run_v3c_reproduction import PROTOCOL

        _, index = original_and_reproduction(reproduction_root)
    per_seed, costs, evidence = [], [], {}
    for run in records:
        rid = run["run_id"]
        run_status = resolved.get(rid, {})
        artifact_id = rid
        provenance_type = "v3_1"
        reference = index.get(rid, {})
        if run["stage"] == 0 and reference.get("provenance_type") != "original" and reference:
            run = dict(run, training_protocol_id=PROTOCOL["training_protocol_id"],
                       evaluation_protocol_id=PROTOCOL["evaluation_protocol_id"])
        if run["stage"] == 0:
            path = Path(reference["path"]) if reference.get("path") else original_root / rid
            artifact_id = reference.get("actual_run_id") or rid
            provenance_type = reference.get("provenance_type") or "historical_display"
            training_status = "completed" if (path / "final_metrics.json").is_file() else "reported_completed"
            if provenance_type == "historical_display" and training_status == "completed":
                provenance_type = "original"
        else:
            training_status = run_status.get("status", "planned")
            path = Path(run_status["result_dir"]) if training_status == "completed" else None
        record = {
            **{key: value for key, value in run.items() if key != "status"},
            "training_status": training_status, "metrics_status": "missing",
            "source_run_id": rid, "actual_run_id": artifact_id if training_status == "completed" else None,
            "provenance_type": provenance_type,
            **dict.fromkeys(METRICS),
        }
        if path and (path / "final_metrics.json").is_file():
            try:
                numeric = numeric_run(path, run["stream"])
                if json.loads((path / "final_metrics.json").read_text()).get("run_id") != artifact_id:
                    raise ValueError("Artifact run ID does not match the registered identity")
            except (ValueError, KeyError, OSError) as err:
                record["missing_reason"] = str(err)
            else:
                record.update(numeric["final"], metrics_status="complete")
                record["missing_reason"] = None
                evidence[rid] = numeric
                folder = destination / "runs" / artifact_id
                folder.mkdir(parents=True, exist_ok=True)
                if run["stage"]:
                    numeric["provenance"] = public_state[rid]
                elif provenance_type == "reference_commit_reproduction":
                    portable = json.loads((reproduction_root / "numeric/runs" / artifact_id / "run_metadata.json").read_text())
                    numeric["provenance"] = portable
                (folder / "numeric.json").write_text(json.dumps(numeric, ensure_ascii=False, indent=2) + "\n")
                cost = {"run_id": rid, "stream": run["stream"], "method_id": run["method_id"]}
                for key in ("training_seconds", "batches", "rollout_completion_tokens", "opsd_effective_examples",
                            "opsd_skipped_long", "num_total_tokens", "inscl_seconds", "replacement_target",
                            "replacement_actual", "n_replay_actual", "replay_repeated"):
                    vals = [v[key] for v in numeric["training"]]
                    cost[key] = sum(vals) if all(v is not None for v in vals) else None
                for key, reducer in (("evaluation_seconds", sum), ("peak_gpu_bytes", max)):
                    vals = [v[key] for v in numeric["stages"]]
                    cost[key] = reducer(vals) if all(v is not None for v in vals) else None
                costs.append(cost)
        elif training_status == "reported_completed":
            record["missing_reason"] = "Original stage and final artifacts are unavailable. Released scores are rounded."
        else:
            record["missing_reason"] = "No validated completed attempt."
        per_seed.append(record)
    three = summarize(per_seed, MAIN_SEEDS)
    five = summarize([row for row in per_seed if row["training_protocol_id"] == FIXED_PROTOCOL and
                      row["target_rho"] == 0.2], MAIN_SEEDS + EXTRA_SEEDS)
    effects, effect_summary = contrasts(per_seed)
    assert len(per_seed) == 134 and len(five) == 4
    tables = {
        "per_seed": per_seed, "mean_std_3seed": three, "seed_sensitivity_5seed": five,
        "paired_effects": effects, "paired_effects_summary": effect_summary, "costs": costs,
    }
    for name, rows in tables.items():
        write_csv(out / f"{name}.csv", rows)
        (out / f"{name}.json").write_text(json.dumps(rows, indent=2) + "\n")
    (out / "status.json").write_text(json.dumps(public_state, indent=2) + "\n")
    (out / "mean_std_3seed.md").write_text("# Three-seed main results\n\n" + summary_table(three) + "\n")
    (out / "seed_sensitivity_5seed.md").write_text("# Five-seed fixed56 rho=0.20 sensitivity\n\n" + summary_table(five) + "\n")
    (out / "per_seed.md").write_text("# Per-seed results\n\n" + table(
        per_seed, ["Run", "Training", "Metrics", *METRIC_LABELS],
        lambda r: [r["run_id"], r["training_status"], r["metrics_status"], *(fmt(r[k]) for k in METRICS)],
    ) + "\n")
    (out / "paired_effects.md").write_text("# Measured paired effects\n\n" + table(
        [r for r in effects if r["status"] == "complete"],
        ["Contrast", "Stream", "Seed", *METRIC_LABELS],
        lambda r: [r["contrast"], r["stream"], r["seed"], *(fmt(r[k]) for k in METRICS)],
    ) + "\n")
    (out / "costs.md").write_text("# Recorded training and evaluation costs\n\n" + table(
        costs, ["Run", "Optimizer steps", "Train seconds", "Eval seconds", "Peak GPU GiB", "InsCL preprocessing seconds"],
        lambda r: [r["run_id"], r["batches"] if r["batches"] is not None else "—", fmt(r["training_seconds"]),
                   fmt(r["evaluation_seconds"]), fmt(r["peak_gpu_bytes"] / 2**30 if r["peak_gpu_bytes"] else None),
                   fmt(r["inscl_seconds"])],
    ) + "\n")
    display = old_display_rows()
    coverage = {
        "corrected": dict(Counter(r["metrics_status"] for r in per_seed if r["stage"] == 0)),
        "corrected_provenance": dict(Counter(r["provenance_type"] for r in per_seed if r["stage"] == 0)),

        **{f"phase{stage}": dict(Counter(r["training_status"] for r in per_seed if r["stage"] == stage))
           for stage in (1, 2)},
        "three_seed_complete": sum(r["status"] == "complete" for r in three),
        "five_seed_complete": sum(r["status"] == "complete" for r in five),
    }
    (out / "coverage.json").write_text(json.dumps(coverage, indent=2) + "\n")
    return per_seed, three, five, effects, evidence, display, coverage


def export_zh(run_root, per_seed, three, five, effects, display, coverage):
    path = run_root / "paper_exports"
    path.mkdir(exist_ok=True)
    sep = "\n\n"
    old = table(
        [r for r in per_seed if r["stage"] == 0],
        ["实验", "Data", *METRIC_LABELS, "证据状态"],
        lambda r: [r["run_id"], r["stream"], *(
            [fmt(r[k]) for k in METRICS] if r["metrics_status"] == "complete" else
            [*display[r["run_id"]], "—", "—", "—"]
        ), r["actual_run_id"] if r["metrics_status"] == "complete" else "原报告展示精度"],
    )
    new = table(
        [r for r in per_seed if r["stage"]],
        ["实验", "Data", *METRIC_LABELS, "运行状态"],
        lambda r: [r["run_id"], r["stream"], *(fmt(r[k]) for k in METRICS), r["training_status"]],
    )
    selected = [r for r in effects if r["status"] == "complete"]
    pair = table(
        selected,
        ["对照", "Data", "seed", *[NAMES[key] for key in CORE_METRICS]],
        lambda r: [r["contrast"], r["stream"], r["seed"], *(fmt(r[k]) for k in CORE_METRICS)],
    ) if selected else "当前缺少完整的同 seed 配对。"
    narrative = analysis_text(per_seed, three, five)
    report = sep.join([
        "# PGDR–OPSD 实验更新", "当前状态及覆盖数", "```json\n" + json.dumps(coverage, indent=2) + "\n```",
        "## 已发布的 v3c 36 个实验", "历史展示值来源为 v3 分支已发布结果，保留原展示精度。", old,
        "## 第一及第二阶段逐 seed 结果", new, "## 三 seed 预注册汇总", summary_table(three),
        "## 五 seed 独立敏感性分析", summary_table(five), "## 同 seed 成对差值", pair,
        "## 当前证据", narrative,
    ]) + "\n"
    (path / "paper_results_zh.md").write_text(report)
    for name in ("Lora实验版本+结果_14指标_更新版.md", "Lora_experiment_versions_results_14metrics.md"):
        doc = path / name
        if doc.is_file():
            marker = "\n<!-- PGDR-OPSD experiment update -->\n"
            preserved = doc.read_text().split(marker, 1)[0]
            doc.write_text(preserved + marker + report)


def analysis_text(per_seed, three, five):
    lines = ["历史 v3c 的展示精度下，PGDR+OPSD 减 Random+OPSD 的 Acc/F 差值在 InstrDialog 上为"
             " +0.006/+0.002，在 InstrDialog++ 上为 −0.020/+0.024。"
             "短流中加入 OPSD 后，Random 和 PGDR 的平均遗忘分别降低 0.028 和 0.019。"
             "长流中 PGDR 加 OPSD 后的平均遗忘增加 0.007。"
             "这些差异随流变化，现有证据无法确定选择器差异的原因。"
             "各批次的逐 seed 表注明结果出处。"]
    for aggregate_rows, label in ((three, "三 seed"), (five, "五 seed")):
        valid = {(r["method_id"], r["stream"]): r for r in aggregate_rows if r["status"] == "complete"}
        rates = sorted({int(r["target_rho"] * 100) for r in per_seed if r["target_rho"] > 0})
        count = 0
        for rate in rates:
            for stream in ("instrdialog", "instrdialogpp"):
                random = valid.get((f"random_rho{rate}_fixed56_ce_opsd", stream))
                pgdr = valid.get((f"pgdr_rho{rate}_fixed56_ce_opsd", stream))
                if random and pgdr:
                    diffs = "，".join(f"{NAMES[key]} {pgdr[key+'_mean']-random[key+'_mean']:+.3f}" for key in CORE_METRICS)
                    lines.append(f"{label} fixed56 在 {stream} 的 {rate}% 下，PGDR 减 Random 的均值差为 {diffs}。")
                    count += 1
        if not count:
            lines.append(f"{label} fixed56 尚无完整对应组。")
    return "\n\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=os.environ.get("OPD_RUN_ROOT"), required="OPD_RUN_ROOT" not in os.environ)
    parser.add_argument("--original-v3c", type=Path, required=True)
    parser.add_argument("--publish", type=Path, default=ROOT / "results/v3_1")
    args = parser.parse_args()
    results = aggregate(args.run_root, args.original_v3c, args.publish)
    per_seed, three, five, effects, _evidence, display, coverage = results
    export_zh(args.run_root, per_seed, three, five, effects, display, coverage)
    print(json.dumps(coverage, indent=2))


if __name__ == "__main__":
    main()
