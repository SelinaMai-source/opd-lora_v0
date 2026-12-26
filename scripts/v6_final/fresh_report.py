"""Export numeric fresh results only. Independent predictions stay private."""
import argparse
import csv
from pathlib import Path
from statistics import fmean

from scripts.v6_final.fresh import LOCK, csv_text, read, require


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(csv_text(rows), encoding="utf-8")
    tmp.replace(path)


def export(root: Path, dest: Path, require_complete=False):
    """Read root/RUN_ID/MODE/complete.json after the controller validates the raw predictions."""
    with (LOCK.parent/"evaluation_matrix.csv").open() as f:
        matrix = list(csv.DictReader(f))
    lock = read(LOCK)
    runs, tasks, classes, by_run = [], {}, [], {}
    for cell in matrix:
        rid, mode = cell["run_id"], cell["mode"]
        path = root/rid/mode/"complete.json"
        if not path.exists():
            require(not require_complete, "missing evaluation "+rid+" "+mode)
            continue
        value = read(path)
        summary = value["summary"]
        require(all(str(summary[k]) == v for k, v in cell.items()) and summary["holdout_sha256"] == lock["sha256"]
                and summary["n"] == (lock["fresh_n"] if mode == "E2" else 1890)
                and summary["Acc"] == fmean(t["Acc"] for t in value["tasks"])
                and by_run.setdefault(rid, summary["adapter_sha256"]) == summary["adapter_sha256"],
                "evaluation registration changed")
        runs.append(summary)
        for t in value["tasks"]:
            require(t["Acc"] == t["correct"]/t["n"] and (mode == "E0" or t["limit"] == 64),
                    "invalid task record")
            row = {k: v for k, v in t.items() if k not in ("labels", "changed_indices")}
            row["changed_indices"] = "|".join(map(str, t["changed_indices"]))
            tasks.setdefault(mode, []).append(dict(run_id=rid, **row))
            if mode == "E2":
                for label in t["labels"]:
                    classes.append(dict(run_id=rid, task_index=t["task_index"], **label))
    if runs:
        _write(dest/"fresh_eval_e0_e1_e2.csv", runs)
    for mode, table in tasks.items():
        _write(dest/"fresh"/(mode+"_tasks.csv"), table)
    if classes:
        _write(dest/"fresh/E2_classes.csv", classes)
    return runs


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--require-complete", action="store_true")
    args = cli.parse_args()
    print("Exported", len(export(args.root, args.dest, args.require_complete)), "inference cells")
