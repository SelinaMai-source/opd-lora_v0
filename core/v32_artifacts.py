"""Private compressed evaluation evidence for v3.2."""
from collections import defaultdict
from pathlib import Path
import gzip
import json
import os


def save_stage_predictions(run_dir, stage, examples):
    totals = defaultdict(lambda: {"n": 0, "strict_correct": 0, "task_aware_correct": 0})
    for example in examples:
        row = totals[example["source_segment_id"]]
        row["n"] += 1
        row["strict_correct"] += bool(example["strict_match"])
        row["task_aware_correct"] += bool(example["task_aware_match"])
    if sorted(totals) != list(range(stage + 1)) or any(row["n"] != 10 for row in totals.values()):
        raise ValueError("v3.2 evaluation predictions do not cover all ten examples per seen task")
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
