"""Add artifact and resume hooks to the frozen v3c trainer in memory."""
from __future__ import annotations

import gzip
import hashlib
import importlib.util
import inspect
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def atomic_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    tmp.replace(path)


def atomic_json(path, payload, indent=2):
    serialize = json.dumps(payload, ensure_ascii=False, indent=indent) + "\n"
    atomic_bytes(path, serialize.encode())


def rewrite_append(path, row):
    path = Path(path)
    # At most one row per stage; an interrupted replace leaves the preceding file intact.
    data = path.read_bytes() if path.is_file() else b""
    atomic_bytes(path, data + (json.dumps(row, ensure_ascii=False) + "\n").encode())


def hash_rows(items):
    return hashlib.sha256(json.dumps(items, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def snapshot_splits(stream):
    from methods.pgdr import example_key, split_train_holdout

    rows = []
    for segment in stream.stream:
        fit, monitor, indices = split_train_holdout(
            segment.train, segment_id=segment.segment_id, seed=456, holdout_n=5,
        )
        keys = [set(map(example_key, group)) for group in (fit, monitor, segment.eval)]
        if tuple(map(len, keys)) != (45, 5, 10) or keys[0] & keys[1] or keys[0] & keys[2] or keys[1] & keys[2]:
            raise ValueError(f"Unexpected overlap or split size at stage {segment.segment_id}")
        def digest(group):
            return hash_rows([(x.instruction, x.input, x.outputs) for x in group])
        rows.append({
            "stage": segment.segment_id, "task": segment.segment_name,
            "fit_sha256": digest(fit), "monitor_sha256": digest(monitor),
            "evaluation_sha256": digest(segment.eval), "monitor_indices": indices,
        })
    return rows


def patch_once(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError(f"Frozen source does not match instrumentation anchor {old[:100]!r}")
    return source.replace(old, new, 1)


def instrument(trainer, evaluator, state):
    import torch
    from collections import defaultdict
    from methods.pgdr import example_key
    from baselines.basic_baselines.ce_opsd_replay.method import CeOpsdReplayMethod
    from core.metrics_utils import _NLG_METRIC_LIBS

    allowed = {}
    evaluation = set()
    monitor = set()
    original_load = trainer._load_stream
    original_budget = CeOpsdReplayMethod._attach_budget_fields
    prediction_counts = {}

    def load_stream(cfg, **kwargs):
        stream = original_load(cfg, **kwargs)
        if len(stream.stream) != cfg["reproduction"]["expected_tasks"]:
            raise ValueError("Unexpected task count")
        splits = snapshot_splits(stream)
        from methods.pgdr import split_train_holdout
        for segment in stream.stream:
            fit, hold, _ = split_train_holdout(
                segment.train, segment_id=segment.segment_id, seed=456, holdout_n=5,
            )
            allowed[segment.segment_id] = set(map(example_key, fit))
            monitor.update(map(example_key, hold))
            evaluation.update(map(example_key, segment.eval))
        work = Path(cfg["paths"]["results_dir"]) / "runs" / cfg["output"]["run_name"]
        atomic_json(work / "splits.json", splits)
        return stream

    def budget(method, **kwargs):
        original_budget(method, **kwargs)
        picks = kwargs["picks"]
        for pick in picks:
            key = example_key(pick.example)
            if key not in allowed[pick.source_segment_id] or key in monitor or key in evaluation:
                raise ValueError("Replay example is outside the recorded historical fit split")
        method._last_replay_log.update(
            n_current=kwargs["n_current"],
            presentations=kwargs["n_current"] + len(picks),
            replay_source_segment_ids=[p.source_segment_id for p in picks],
            replay_example_sha256=[hash_rows(example_key(p.example)) for p in picks],
        )

    def save_predictions(*, save_dir, segment_id, examples, normalization_cfg, generation_cfg):
        stats = defaultdict(lambda: {"n": 0, "strict_correct": 0, "task_aware_correct": 0})
        for ex in examples:
            task = stats[ex["source_segment_id"]]
            task["n"] += 1
            task["strict_correct"] += bool(ex["strict_match"])
            task["task_aware_correct"] += bool(ex["task_aware_match"])
        if set(stats) != set(range(segment_id + 1)) or any(row["n"] != 10 for row in stats.values()):
            raise ValueError("Missing evaluation predictions")
        prediction_counts[segment_id] = dict(stats)
        payload = {"segment_id": segment_id, "normalization_cfg": normalization_cfg,
                   "generation_cfg": generation_cfg, "examples": examples}
        # Keep the complete private predictions while bounding disk use across 36 runs.
        data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
        atomic_bytes(Path(save_dir) / f"eval_segment_{segment_id:03d}.json.gz", gzip.compress(data, 5, mtime=0))

    def add_evaluation_metrics(eval_metrics, segment_id, started):
        eval_metrics["evaluation_seconds"] = time.monotonic() - started
        eval_metrics["peak_gpu_bytes"] = torch.cuda.max_memory_allocated()
        extra = eval_metrics["extra"]
        extra["metric_libraries"] = dict(_NLG_METRIC_LIBS)
        extra["task_counts"] = prediction_counts.pop(segment_id)

    trainer._load_stream = load_stream
    CeOpsdReplayMethod._attach_budget_fields = budget
    trainer.save_json = atomic_json
    trainer.append_jsonl = rewrite_append
    evaluator._save_debug_examples = save_predictions
    trainer._v3c_add_evaluation_metrics = add_evaluation_metrics
    trainer._v3c_save_stage = state.save_stage
    trainer._v3c_resume_stage = state.resume_stage
    trainer._v3c_torch = torch
    trainer._v3c_time = time
    trainer._v3c_smoke_stop = os.environ.get("OPD_V3C_SMOKE_STOP_AFTER")

    source = inspect.getsource(trainer.run_baseline)
    source = patch_once(source, "    for seg in stream_segments:\n", """    repro = cfg["reproduction"]
    checkpoint = Path(repro["checkpoint"])
    if checkpoint.is_file():
        rows, historical_best_per_segment, historical_best_task_aware_per_segment = _v3c_resume_stage(
            checkpoint, lora=lora, method=method, new_run_dir=run_paths.run_dir, config_id=repro["identity"],
        )
        segment_metrics_rows.extend(rows)
        seen_segments = list(stream_segments[:len(rows)])
        if rows:
            last_stage = Path(run_paths.run_dir) / f"segment_{len(rows)-1:03d}" / "eval_metrics.json"
            last_eval_metrics = json.loads(last_stage.read_text())
    for seg in stream_segments[len(seen_segments):]:
        _v3c_torch.cuda.reset_peak_memory_stats()
        train_started = _v3c_time.monotonic()
""")
    source = patch_once(source, '        logger.log(f"Train metrics:', """        train_metrics["training_seconds"] = _v3c_time.monotonic() - train_started
        train_metrics["optimizer"] = [
            {key: value for key, value in group.items() if key != "params"}
            for group in lora._optimizer.param_groups
        ]
        logger.log(f"Train metrics:""")
    source = patch_once(source, "        eval_metrics = evaluate_stream(", """        eval_started = _v3c_time.monotonic()
        eval_metrics = evaluate_stream(""")
    source = patch_once(source, "        last_eval_metrics = eval_metrics\n", """        _v3c_add_evaluation_metrics(eval_metrics, seg.segment_id, eval_started)
        last_eval_metrics = eval_metrics
""")
    source = patch_once(source, "        if tracker is not None:\n            tracker.log_segment_row(row)\n", """        if tracker is not None:
            tracker.log_segment_row(row)
        _v3c_save_stage(
            checkpoint, lora=lora, method=method, row_history=segment_metrics_rows,
            strict_best=historical_best_per_segment, aware_best=historical_best_task_aware_per_segment,
            run_dir=run_paths.run_dir, config_id=repro["identity"],
        )
        if _v3c_smoke_stop and len(segment_metrics_rows) == int(_v3c_smoke_stop):
            raise RuntimeError("Intentional smoke interruption after durable stage checkpoint")
""")
    exec(compile(source, str(Path(trainer.__file__)), "exec"), trainer.__dict__)


def main():
    reference = Path(sys.argv.pop(1)).resolve()
    sys.path.insert(0, str(reference))
    from core import evaluate, train
    if Path(train.__file__).resolve().parent.parent != reference:
        raise RuntimeError("The trainer was not loaded from the frozen worktree")
    spec = importlib.util.spec_from_file_location("v3c_stage_io", REPO / "core/v31_state.py")
    state = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(state)
    instrument(train, evaluate, state)
    train.main()


if __name__ == "__main__":
    main()
