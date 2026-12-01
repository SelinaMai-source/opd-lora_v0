"""Publish verified v3c originals and frozen-reference trajectories by explicit identity."""
from __future__ import annotations

import argparse
import csv
import io
import json
from collections import Counter
from pathlib import Path

import yaml

from scripts.backfill_history import write_csv
from scripts.export_v31_results import (
    METRICS, METRIC_LABELS, contrasts, corrected_entries, fmt, numeric_run, old_display_rows, summarize,
    summary_table, table,
)
from scripts.run_v3c_reproduction import PROTOCOL, ROOT, sha256
from scripts.v31_matrix import MAIN_SEEDS
from scripts.v3c_repro_instrument import atomic_bytes, atomic_json


def write_jsonl(dest, rows):
    atomic_bytes(dest, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode())


def write_matrix(path, matrix):
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    stages = sorted(map(int, matrix))
    writer.writerow(["stage", *(f"task_{s+1}" for s in stages)])
    for stage in stages:
        scores = matrix.get(stage, matrix.get(str(stage)))
        writer.writerow([stage+1, *(scores.get(t, scores.get(str(t))) for t in stages)])
    atomic_bytes(path, buffer.getvalue().encode())


def public_config(raw):
    cfg = yaml.safe_load(raw.read_text())
    cfg.pop("__config_path__", None)
    cfg["paths"].update(results_dir="${OPD_RUN_ROOT}", processed_stream_dir="${OPD_DATA_ROOT}")
    cfg["model"]["hf_model_name_or_path"] = "${OPD_MODEL_ROOT}"
    if "reproduction" in cfg:
        cfg["reproduction"]["checkpoint"] = "${OPD_RUN_ROOT}/resume.pt"
    return cfg


def export_run(path, row, public_root):
    meta = json.loads((path / "run_metadata.json").read_text())
    if meta["actual_run_id"] != path.name or meta["source_run_id"] != row["original_run_id"]:
        raise ValueError("Reproduction metadata does not match its registered identity")
    if meta["smoke"]:
        return
    numeric = numeric_run(path, row["stream"])
    public_meta = {k: v for k, v in meta.items() if k != "command"}
    launcher = "v3c_repro_offload.py" if meta.get("cpu_offload_stages") else "v3c_repro_instrument.py"
    public_meta["command"] = "python scripts/" + launcher + " ${FROZEN_WORKTREE} --config ${EFFECTIVE_CONFIG}"
    public_meta["environment"] = json.loads((path / "environment.json").read_text())
    public_meta["splits"] = json.loads((path / "splits.json").read_text())
    numeric["provenance"] = public_meta
    config = public_config(path / "config_snapshot.yaml")
    dest = public_root / "runs" / path.name
    for target in (path, dest):
        atomic_json(target / "numeric.json", numeric)
        write_matrix(target / "strict_accuracy_matrix.csv", numeric["strict_matrix"])
        write_matrix(target / "task_aware_accuracy_matrix.csv", numeric["task_aware_matrix"])
    atomic_bytes(dest / "config_snapshot.yaml", yaml.safe_dump(config, allow_unicode=True).encode())
    atomic_json(dest / "run_metadata.json", public_meta)
    write_jsonl(path / "stage_metrics.jsonl", numeric["stages"])
    write_jsonl(path / "training_metrics.jsonl", numeric["training"])
    log = path / "replay_log.jsonl"
    if log.is_file():
        atomic_bytes(path / "replay_selection.jsonl", log.read_bytes())
    retained = [p for p in sorted(path.rglob("*")) if p.is_file() and p.name != "artifact_manifest.json"]
    atomic_json(path / "artifact_manifest.json", {
        "files": {str(p.relative_to(path)): {"sha256": sha256(p), "bytes": p.stat().st_size}
                  for p in retained},
    })


def original_and_reproduction(root):
    recovery = json.loads((root / "recovery_manifest.json").read_text())
    status_file = root / "status.json"
    state = json.loads(status_file.read_text()) if status_file.is_file() else {}
    rows = {}
    for item in recovery:
        source = item["original_run_id"]
        row = {"source_run_id": source, "reproduction_run_id": item["reproduction_run_id"],
               "actual_run_id": None, "validation_status": "pending", "provenance_type": None}
        if item["original_path"]:
            path = Path(item["original_path"])
            numeric_run(path, item["stream"])
            row.update(actual_run_id=source, validation_status="complete", provenance_type="original",
                       path=str(path))
        else:
            run = state.get(item["reproduction_run_id"], {})
            row["validation_status"] = run.get("status", "pending")
            if run.get("status") == "complete":
                path = Path(run["result_dir"])
                meta = json.loads((path / "run_metadata.json").read_text())
                final = json.loads((path / "final_metrics.json").read_text())
                if (meta["source_run_id"], meta["actual_run_id"], final["run_id"], meta["smoke"]) != (
                    source, item["reproduction_run_id"], item["reproduction_run_id"], False,
                ):
                    raise ValueError(f"Invalid actual identity for {source}")
                row.update(actual_run_id=meta["actual_run_id"], provenance_type="reference_commit_reproduction",
                           path=str(path))
        rows[source] = row
    return recovery, rows


def comparison_report(path, per_seed, three, comparisons, coverage, effects=()):
    report = ["# v3c recovery and reproduction", "The historical results were released to three decimals. "
              "Differences use those displayed values and full-precision recovered or reproduced measurements.",
              f"{coverage.get('complete', 0)} of 36 experimental conditions have validated records.",
              "## Per-seed results", table(per_seed, ["Source run", "Actual run", "Status", *METRIC_LABELS],
                     lambda r: [r["run_id"], r["actual_run_id"] or "—", r["metrics_status"],
                                *(fmt(r[key]) for key in METRICS)]),
              "## Three-seed results", summary_table(three), "## Comparison with historical values",
              table(comparisons, ["Original run", "Actual run", "Old Acc", "Measured Acc", "Δ Acc",
                                  "Old Forgetting", "Measured Forgetting", "Δ Forgetting", "Status"],
                    lambda r: [r["original_run_id"], r["actual_run_id"] or "—",
                               *(fmt(r[f"{prefix}{metric}"]) for metric in ("seen_avg_score", "forgetting")
                                 for prefix in ("old_", "measured_", "delta_")), r["status"]])]
    observed = [r for r in effects if r["status"] == "complete"]
    if observed:
        report.extend(["## Paired effects within the same protocol",
                       table(observed, ["Contrast", "Benchmark", "n", "Accuracy Δ", "Forgetting Δ",
                                        "Historical Accuracy Δ", "Learning Accuracy Δ", "BWT Δ"],
                             lambda r: [r["contrast"], r["stream"], r["n"],
                                        *(fmt(r[m + "_mean"]) for m in ("seen_avg_score", "forgetting",
                                         "historical_accuracy", "learning_accuracy", "bwt"))])])
    atomic_bytes(path, ("\n\n".join(report) + "\n").encode())


def export_all(root, destination=None):
    destination = destination or root / "numeric"
    destination.mkdir(parents=True, exist_ok=True)
    recover, index = original_and_reproduction(root)
    display = old_display_rows()
    per_seed, comparisons, replay_audits = [], [], []
    for entry in corrected_entries():
        source = entry["run_id"]
        record = index[source]
        info = dict(entry, actual_run_id=record["actual_run_id"], provenance_type=record["provenance_type"],
                    metrics_status="missing", **dict.fromkeys(METRICS))
        if record["provenance_type"] != "original":
            info.update(training_protocol_id=PROTOCOL["training_protocol_id"],
                        evaluation_protocol_id=PROTOCOL["evaluation_protocol_id"])
        if record["validation_status"] == "complete":
            path = Path(record["path"])
            numeric = numeric_run(path, entry["stream"])
            info.update(numeric["final"], metrics_status="complete")
            replay_audits.extend(
                {"original_run_id": source, "actual_run_id": record["actual_run_id"], **audit}
                for audit in numeric["training"]
            )
            if record["provenance_type"] == "reference_commit_reproduction" and destination != root / "numeric":
                import shutil

                source_dir = root / "numeric/runs" / record["actual_run_id"]
                target_dir = destination / "runs" / record["actual_run_id"]
                shutil.copytree(source_dir, target_dir, dirs_exist_ok=True)
                write_matrix(target_dir / "strict_accuracy_matrix.csv", numeric["strict_matrix"])
                write_matrix(target_dir / "task_aware_accuracy_matrix.csv", numeric["task_aware_matrix"])
        per_seed.append(info)
        comparison = {"original_run_id": source, "actual_run_id": info["actual_run_id"],
                      "status": record["validation_status"], "provenance_type": info["provenance_type"],
                      "evaluation_protocol_id": info["evaluation_protocol_id"]}
        for metric, value in zip(METRICS, display[source]):
            old = float(value)
            comparison.update({f"old_{metric}": old, f"measured_{metric}": info[metric],
                               f"delta_{metric}": info[metric] - old if info[metric] is not None else None})
        comparisons.append(comparison)
    coverage = dict(Counter(row["validation_status"] for row in index.values()))
    three = summarize(per_seed, MAIN_SEEDS)
    pairs, effects = contrasts(per_seed)
    for name, data in {
        "recovery_manifest": [{k: v for k, v in row.items() if k != "original_path"} for row in recover],
        "run_manifest": [{k: v for k, v in row.items() if k != "path"} for row in index.values()],
        "per_seed": per_seed, "mean_std_3seed": three, "original_vs_reproduced": comparisons,
        "paired_effects": pairs, "paired_effects_summary": effects, "replay_budget_by_stage": replay_audits,
    }.items():
        write_csv(destination / f"{name}.csv", data)
        atomic_json(destination / f"{name}.json", data)
    atomic_json(destination / "coverage.json", coverage)
    retained = [
        {"actual_run_id": info["actual_run_id"], "stream": info["stream"],
         **json.loads((destination / "runs" / info["actual_run_id"] / "numeric.json").read_text())["strict_matrix"][
             str(18 if info["stream"] == "instrdialog" else 37)
         ]}
        for info in per_seed if info["provenance_type"] == "reference_commit_reproduction"
        and info["metrics_status"] == "complete"
    ]
    write_csv(destination / "final_task_retention.csv", retained)
    comparison_report(destination / "ACL_v3c_Reproduction_14Metrics.md", per_seed, three, comparisons, coverage, effects)
    return coverage


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    print(json.dumps(export_all(parser.parse_args().root), indent=2))
