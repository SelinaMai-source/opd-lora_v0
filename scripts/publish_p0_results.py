"""Publish validated v3c and InsCL numeric snapshots without exposing raw run files."""
from __future__ import annotations

import argparse
import csv
import fcntl
import io
import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from scripts.export_v31_paper import export
from scripts.export_v31_results import METRICS, aggregate, export_zh, fmt, summary_table, table
from scripts.export_v3c_reproduction import export_all
from scripts.plot_v31_results import plot, plot_v3c_reproduction
from scripts.run_p0_inscl import export_inscl
from scripts.run_v3c_reproduction import PROTOCOL, ROOT, git
from scripts.v3c_repro_instrument import atomic_bytes, atomic_json

SOURCE_HASH = "c3daa9866d42c6454a50de663b03aa8582e6cffc4de3bbb07a9bcdbf53a43779"
HISTORY_UPDATE = "\n<!-- PGDR-OPSD experiment update -->\n"


def update_master_manifest(checkout, records):
    path = checkout / "results/manifest.csv"
    with path.open() as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames)
        rows = [r for r in reader if r["experiment_version"] != "v3c_reproduction"]
    for key in ("original_run_id", "training_protocol_id", "evaluation_protocol_id"):
        if key not in fields:
            fields.append(key)
    for item in records:
        if item["provenance_type"] != "reference_commit_reproduction":
            continue
        actual = item["actual_run_id"]
        rows.append({
            "run_id": actual, "original_run_id": item["source_run_id"],
            "experiment_version": "v3c_reproduction",
            "training_protocol_id": PROTOCOL["training_protocol_id"],
            "evaluation_protocol_id": PROTOCOL["evaluation_protocol_id"],
            "benchmark": "instrdialogpp" if "_instrdialogpp_" in actual else "instrdialog",
            "seed": actual.rsplit("seed", 1)[-1],
            "source_commit": PROTOCOL["reference_commit"],
            "config_path": f"results/v3c_reproduction/runs/{actual}/config_snapshot.yaml",
            "metrics_path": f"results/v3c_reproduction/runs/{actual}/numeric.json",
            "run_status": "completed", "verification_status": "validated stages and metrics",
        })
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    atomic_bytes(path, buffer.getvalue().encode())


def combined_history(run_root, report, source):
    from scripts.run_v3c_reproduction import sha256

    if sha256(source) != SOURCE_HASH:
        raise ValueError("Historical source Markdown hash differs")
    directory = run_root / "paper_exports"
    update = directory / "Lora_experiment_versions_results_14metrics.md"
    full = update.read_text()
    if HISTORY_UPDATE not in full:
        raise ValueError("Missing boundary after the historical tables")
    translated_heading = "# PGDR–OPSD 历史实验和 v3c 复现\n\n"
    repro = report.read_text().replace("# v3c recovery and reproduction", "## v3c 原始记录核查和复现", 1)
    data = json.loads((report.parent / "per_seed.json").read_text())
    labels = ["Seen-Avg Acc↑", "Seen-Avg Task-aware Acc↑", "Forgetting↓", "Task-Aware Forgetting↓",
              "Token F1↑", "ROUGE-L↑", "BLEU↑", "LCS Overlap↑", "Current-Seg Acc↑",
              "Current-Seg Task-aware Acc↑", "Task-aware Score Mean↑", "Historical Accuracy↑",
              "Learning Accuracy↑", "BWT↑"]
    seed_table = table(data, ["版本", "内容", "Data", *labels, "结果解释"], lambda r: [
        "v3c 参考提交复现" if r["provenance_type"] == "reference_commit_reproduction" else "v3c",
        r["actual_run_id"] or r["run_id"], r["stream"],
        *(fmt(r[m]) for m in METRICS), "完整原始精度" if r["metrics_status"] == "complete" else "缺失或待运行",
    ])
    reproduction_text = "\n\n".join(["## v3c 逐 seed 结果", seed_table,
                                    "## v3c 三 seed 汇总",
                                    summary_table(json.loads((report.parent / "mean_std_3seed.json").read_text())),
                                    repro])
    out = directory / "Lora_experiment_versions_results_14metrics_v3c_recovered.md"
    atomic_bytes(out, (translated_heading + full + "\n\n" + reproduction_text).encode())


def read_status(root):
    path = root / "status.json"
    return json.loads(path.read_text()) if path.is_file() else {}


def signature(run_root):
    v3c = read_status(run_root / "v3c_reproduction")
    inscl = read_status(run_root / "inscl_intent_json")
    return {
        "v3c_complete": sorted(k for k, v in v3c.items() if v["status"] == "complete"),
        "v3c_failed": sorted(k for k, v in v3c.items() if v["status"] == "failed"),
        "inscl_terminal": {k: v["status"] for k, v in inscl.items() if v["status"] in {"completed", "failed", "blocked"}},
    }


def update_snapshot(run_root, original, history, checkout):
    legacy = checkout / "results/v3c_reproduction"
    legacy.mkdir(parents=True, exist_ok=True)
    export_all(run_root / "v3c_reproduction", legacy)
    figures = plot_v3c_reproduction(legacy)
    normalization = checkout / "results/v3_1"
    rows = aggregate(run_root, original, normalization)
    integrated_figures = plot(normalization)
    for name in figures["figures"]:
        entry = "v3c_" + name
        for extension in ("pdf", "png"):
            shutil.copy2(legacy / "figures" / f"{name}.{extension}",
                         normalization / "figures" / f"{entry}.{extension}")
        integrated_figures["figures"].append(entry)
    atomic_json(normalization / "figures/manifest.json", integrated_figures)
    export_zh(run_root, rows[0], rows[1], rows[2], rows[3], rows[5], rows[6])
    report = legacy / "ACL_v3c_Reproduction_14Metrics.md"
    shutil.copy2(report, checkout / "docs/ACL_v3c_Reproduction_14Metrics.md")
    combined_history(run_root, report, history)
    update_master_manifest(checkout, json.loads((legacy / "run_manifest.json").read_text()))
    inscl = run_root / "inscl_intent_json"
    inscl_outputs = export_inscl(inscl, checkout / "results/inscl_intent_json")
    atomic_json(normalization / "aggregate/coverage.json", {
        **rows[6], "inscl_intent_json": {s: sum(r["training_status"] == s for r in inscl_outputs)
                                       for s in ("completed", "failed", "blocked", "running", "planned")},
    })
    output = run_root / "paper_exports/v3c_reproduction"
    output.mkdir(parents=True, exist_ok=True)
    export(normalization, output)
    shutil.copy2(report, output / report.name)


def push_snapshot(run_root, original, history):
    git(ROOT, "fetch", "origin", "v3")
    remote_head = git(ROOT, "rev-parse", "FETCH_HEAD")
    with tempfile.TemporaryDirectory(prefix="p0-v3c-publish-") as working:
        checkout = Path(working) / "checkout"
        git(ROOT, "worktree", "add", "--detach", str(checkout), remote_head)
        try:
            update_snapshot(run_root, original, history, checkout)
            git(checkout, "add", "--", "results/v3_1", "results/v3c_reproduction",
                "results/inscl_intent_json", "results/manifest.csv", "docs/ACL_v3c_Reproduction_14Metrics.md")
            if not git(checkout, "diff", "--cached", "--name-only"):
                return remote_head
            git(checkout, "diff", "--cached", "--check")
            git(checkout, "commit", "-m", "Publish validated v3c reproduction and InsCL results")
            revision = git(checkout, "rev-parse", "HEAD")
            git(checkout, "push", "origin", "HEAD:refs/heads/v3")
            got = git(checkout, "ls-remote", "--exit-code", "origin", "refs/heads/v3").split()[0]
            if got != revision:
                raise RuntimeError("The remote head does not match the published snapshot")
            git(checkout, "ls-tree", "-r", revision, "--", "results/v3c_reproduction/runs", "results/v3_1/aggregate")
            return revision
        finally:
            git(ROOT, "worktree", "remove", "--force", str(checkout))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    lock = args.run_root / "v3c_reproduction/publish.lock"
    marker = args.run_root / "v3c_reproduction/publication.json"
    with lock.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        previous = json.loads(marker.read_text()).get("signature") if marker.is_file() else None
        while True:
            latest = signature(args.run_root)
            if previous != latest or args.once:
                try:
                    revision = push_snapshot(args.run_root, args.original, args.history)
                except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
                    print(f"Publication will retry: {error}", flush=True)
                    if isinstance(error, subprocess.CalledProcessError) and error.stdout:
                        print(error.stdout[:2500], flush=True)
                    if args.once:
                        raise
                else:
                    atomic_json(marker, {"commit": revision, "signature": latest})
                    print(f"Verified remote snapshot {revision} with {len(latest['v3c_complete'])}/36 v3c runs",
                          flush=True)
                    previous = latest
            if args.once or previous == latest and len(latest["inscl_terminal"]) == 6:
                break
            time.sleep(60)


if __name__ == "__main__":
    main()
