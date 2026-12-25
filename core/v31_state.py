"""Durable stage boundary state for the registered v3.1 runs."""
from __future__ import annotations

import json
import os
import random
import shutil
from pathlib import Path

import numpy as np
import torch

from core.utils import save_jsonl


METHOD_STATE = (
    "_memories", "_holdouts", "_holdout_best", "_forgetting_by_segment", "ema_shadow",
    "_inscl_task_instructions", "_inscl_embeddings", "_inscl_tags", "phrase_vectors",
    "_v6_monitor_rows", "_v6_original_ids", "_v7_monitor", "_v7_original_ids",
)


def save_stage(path, *, lora, method, row_history, strict_best, aware_best, run_dir, config_id):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_suffix(".tmp")
    state = {
        "config_id": config_id, "run_dir": str(run_dir),
        "lora": {name: param.detach().cpu() for name, param in lora.peft_model.named_parameters()
                 if "lora_" in name},
        "adapter_steps": lora._adapter_steps,
        "optimizer": lora._optimizer.state_dict(),
        "method": {key: getattr(method, key) for key in METHOD_STATE if hasattr(method, key)},
        "rows": row_history, "strict_best": strict_best, "aware_best": aware_best,
        "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
        "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all(),
    }
    with temp.open("wb") as handle:
        torch.save(state, handle)
        handle.flush()
        os.fsync(handle.fileno())
    temp.replace(destination)


def resume_stage(path, *, lora, method, new_run_dir, config_id):
    """Load the last committed stage boundary produced locally by this runner."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state["config_id"] != config_id:
        raise ValueError("Checkpoint identity differs from the current run configuration")
    old = Path(state["run_dir"])
    new = Path(new_run_dir)
    if old != new:
        for row in state["rows"]:
            sid = row["segment_id"]
            stage = f"segment_{sid:03d}"
            shutil.copytree(old / stage, new / stage)
            for debug in (old / "eval_debug").glob(f"eval_segment_{sid:03d}.json*"):
                if debug.name.endswith((".json", ".json.gz")):
                    (new / "eval_debug").mkdir(exist_ok=True)
                    shutil.copy2(debug, new / "eval_debug" / debug.name)
        save_jsonl(str(new / "metrics.jsonl"), state["rows"])
        logs = old / "replay_log.jsonl"
        if "_v6_monitor_rows" in state["method"] or "_v7_monitor" in state["method"]:
            # The old append-only log can end in a torn line for the interrupted
            # stage. Only committed stage files are authoritative on resumption.
            replay = []
            for row in state["rows"]:
                sid = row["segment_id"]
                metrics = json.loads((new / f"segment_{sid:03d}" / "train_metrics.json").read_text())
                replay.append(dict(metrics["replay_log"], segment_id=sid))
            save_jsonl(str(new / logs.name), replay)
        elif logs.exists():
            restored = {r["segment_id"] for r in state["rows"]}
            replay = [json.loads(line) for line in logs.read_text().splitlines()]
            save_jsonl(str(new / logs.name), [r for r in replay if r["segment_id"] in restored])
    saved = state["lora"]
    active = {name: param for name, param in lora.peft_model.named_parameters() if "lora_" in name}
    if active.keys() != saved.keys():
        raise ValueError("Checkpoint adapter parameters differ from the active model")
    with torch.no_grad():
        for name, param in active.items():
            param.copy_(saved[name])
    lora._adapter_steps = state["adapter_steps"]
    lora._optimizer.load_state_dict(state["optimizer"])
    for key, value in state["method"].items():
        setattr(method, key, value)
    random.setstate(state["python_rng"])
    np.random.set_state(state["numpy_rng"])
    torch.set_rng_state(state["torch_rng"])
    torch.cuda.set_rng_state_all(state["cuda_rng"])
    return state["rows"], state["strict_best"], state["aware_best"]
