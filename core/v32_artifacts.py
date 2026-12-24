"""Private compressed evaluation evidence for v3.2."""
from collections import defaultdict
from pathlib import Path
import gzip
import json
import os


def save_stage_predictions(run_dir, stage, examples, *, expected_counts=None):
    totals = defaultdict(lambda: {"n": 0, "strict_correct": 0, "task_aware_correct": 0})
    for example in examples:
        row = totals[example["source_segment_id"]]
        row["n"] += 1
        row["strict_correct"] += bool(example["strict_match"])
        row["task_aware_correct"] += bool(example["task_aware_match"])
    if expected_counts is None:
        expected_counts = {sid: 10 for sid in range(stage + 1)}
    if {k: v["n"] for k, v in totals.items()} != expected_counts:
        raise ValueError("Unexpected evaluation prediction coverage")
    directory = Path(run_dir) / "eval_debug"
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"eval_segment_{stage:03d}.json.gz"
    temporary = target.with_suffix(".tmp")
    with temporary.open("wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as compressed:
            compressed.write(json.dumps({"segment_id": stage, "examples": examples},
                                        ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        raw.flush()
        os.fsync(raw.fileno())
    temporary.replace(target)
    return dict(totals)
