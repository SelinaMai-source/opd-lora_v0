"""Validate recorded attempts and choose a common lambda from train monitors only."""
from __future__ import annotations

import json
import math
from pathlib import Path
import statistics

from scripts import run_v31_queue as engine, run_v4
from scripts.acl_plan import CALIBRATION, OURS, SEEDS, STREAMS, WEIGHTS
from scripts.v4_review import approve, digest


def read(path):
    return json.loads(path.read_bytes())


def validated_summary(root, *, manifest=None):
    entries = read(manifest or root / "manifest.json")
    statuses = read(root / "status.json")
    if set(statuses) != {e["run_id"] for e in entries}:
        raise ValueError("Run identifiers differ from registration")
    for e in entries:
        rid = e["run_id"]
        status = statuses[rid]
        if status["status"] != "completed":
            raise ValueError(f"Unfinished run {rid}")
        attempt = status["attempts"][-1]
        path = Path(attempt["attempt_dir"]).resolve()
        config = Path(e["config"]).resolve()
        if not path.is_relative_to(root.resolve()) or not config.is_relative_to(root.resolve()):
            raise ValueError(f"Unexpected run location for {rid}")
        if (any(attempt[k] != e[k] for k in ("run_id", "git_sha", "config_sha256", "data_sha256", "model_sha256"))
                or engine.sha256(config) != e["config_sha256"]
                or engine.sha256(path / "effective_config.yaml") != attempt["effective_config_sha256"]):
            raise ValueError(f"Configuration or source changed for {rid}")
        if run_v4.validate_v4(e, path) != Path(status["result_dir"]):
            raise ValueError(f"Unregistered result path for {rid}")
    result = run_v4.build_summary(entries, statuses)
    if digest(result) != digest(read(root / "summary.json")):
        raise ValueError("Recomputed results differ from summary.json")
    return result


def review_screen(stage1, plan, approval):
    if digest(read(stage1 / "manifest.json")) != plan["stage1_manifest"]:
        raise ValueError("Stage 1 registration changed")
    summary = validated_summary(stage1)
    approve(summary, OURS, approval)
    return dict(plan=digest(plan), scope=OURS, stage1_summary=digest(summary))


def monitor_scores(root, weight):
    """The 5 held-out training rows per task were also used by the selector."""
    rows, splits = {}, {}
    statuses = read(root / "status.json")
    for e in read(root / "manifest.json"):
        if e["method_id"] != OURS:
            continue
        stream, seed = e["stream"], e["seed"]
        key = f"{stream}/{seed}"
        if key in rows or statuses[e["run_id"]]["status"] != "completed":
            raise ValueError("Repeated or incomplete calibration cell")
        folder = Path(statuses[e["run_id"]]["result_dir"])
        counts = len(e["counts"])
        indices = []
        for sid in range(counts):
            metrics = read(folder / f"segment_{sid:03d}/train_metrics.json")
            audit = metrics["holdout_audit"]
            held = audit["holdout_indices"]
            if (metrics["lambda_opsd"] != weight or metrics["gate_scope"] != "compat_replay"
                    or metrics["monitor"] != "train_holdout" or metrics["holdout_seed"] != 456
                    or len(set(held)) != 5 or audit["segment_id"] != sid
                    or any(audit[k] for k in ("eval_split_read_for_selection", "holdout_in_train", "holdout_in_memory"))):
                raise ValueError(f"Invalid calibration protocol at {key} task {sid}")
            indices.append(held)
        samples = audit["holdout_forgetting_by_segment"]
        scores = [item["accuracy"] for item in samples]
        if (sorted(item["segment_id"] for item in samples) != list(range(counts))
                or not all(math.isfinite(x) and 0 <= x <= 1 for x in scores)):
            raise ValueError("Incomplete final train monitor")
        rows[key] = statistics.mean(scores)
        splits[key] = digest(indices)
    if set(rows) != {f"{stream}/{seed}" for stream in STREAMS for seed in SEEDS}:
        raise ValueError("Calibration needs all six cells per weight")
    return rows, splits


def recommendation(scores):
    if set(scores) != set(WEIGHTS):
        raise ValueError("Expected all three weights")
    records = {}
    for weight, rows in scores.items():
        means = {stream: statistics.mean(rows[f"{stream}/{seed}"] for seed in SEEDS)
                 for stream in STREAMS}
        records[str(weight)] = dict(by_seed=rows, by_stream=means, mean=statistics.mean(means.values()))
    # Equality within round-off is resolved in favor of the smaller weight.
    best = max(r["mean"] for r in records.values())
    return dict(candidates=records,
                recommended_lambda=min(w for w in WEIGHTS if best - records[str(w)]["mean"] <= 1e-12))


def calibration_review(stage1, main, decision):
    scores, splits = monitor_scores(stage1, .2)
    cells = {.2: scores}
    summaries = {}
    for group, weight in CALIBRATION.items():
        root = main / group
        summary = validated_summary(root)
        summaries[group] = digest(summary)
        cells[weight], current = monitor_scores(root, weight)
        if current != splits:
            raise ValueError("Calibration changed the train/monitor split")
    result = dict(selection="final_train_monitor_task_macro_equal_seed_equal_stream",
                  tie_break="lower_lambda", uses_evaluation_for_ranking=False,
                  adaptive_training_monitors=True, requires_manual_approval=True,
                  stage1_decision=digest(decision), calibration_summaries=summaries,
                  monitor_splits=splits, **recommendation(cells))
    return dict(**result, review_digest=digest(result))


def review_weight(review, selected, approval):
    evidence = {k: v for k, v in review.items() if k != "review_digest"}
    if not approval or approval != review["review_digest"] or approval != digest(evidence):
        raise ValueError("Approval must identify the exact calibration review")
    if selected not in WEIGHTS:
        raise ValueError("Choose a single calibrated lambda")
    return dict(review_digest=approval, selected_lambda=selected,
                recommended_lambda=review["recommended_lambda"])
