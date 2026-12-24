"""Validate recorded attempts and choose a common lambda from train monitors only."""
from __future__ import annotations

import json
import math
from pathlib import Path
import statistics

from scripts.acl_plan import CALIBRATION, OURS, SEEDS, STREAMS, WEIGHTS
from scripts.v4_review import digest


def read(path):
    return json.loads(path.read_bytes())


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
