"""Run the six approved structured-intent InsCL experiments in their own root."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from scripts.export_v31_results import numeric_run, summarize
from scripts.run_v3c_reproduction import wait_gpu
from scripts.v31_matrix import MAIN_SEEDS, ROOT
from scripts.v3c_repro_instrument import atomic_json


MANIFEST = ROOT / "experiments/inscl_intent_json/manifest.json"


def export_inscl(run_root, destination, *, manifest=MANIFEST):
    state_file = run_root / "status.json"
    state = json.loads(state_file.read_text()) if state_file.is_file() else {}
    outputs = []
    for entry in json.loads(manifest.read_text()):
        identity = entry["run_id"]
        current = state.get(identity, {})
        row = dict(entry, training_status=current.get("status", "planned"), metrics_status="missing")
        if current.get("status") == "completed":
            path = Path(current["result_dir"])
            actual = json.loads((path / "final_metrics.json").read_text())["run_id"]
            if actual != identity:
                raise ValueError("InsCL artifact identity mismatch")
            numeric = numeric_run(path, entry["stream"])
            numeric["provenance"] = {
                "source_run_id": entry["source_run_id"], "actual_run_id": actual,
                "training_protocol_id": entry["training_protocol_id"],
                "evaluation_protocol_id": entry["evaluation_protocol_id"],
                "attempts": [{k: v for k, v in item.items() if k not in {"attempt_dir", "command", "pid"}}
                             for item in current["attempts"]],
            }
            row.update(numeric["final"], metrics_status="complete")
            atomic_json(destination / "runs" / identity / "numeric.json", numeric)
        outputs.append(row)
    atomic_json(destination / "per_seed.json", outputs)
    atomic_json(destination / "mean_std_3seed.json", summarize(outputs, MAIN_SEEDS))
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run-root", "v31-root", "model-root", "data-root"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    caches = args.run_root / "caches"
    caches.mkdir(parents=True, exist_ok=True)
    for name in ("inscl_deps", "inscl_json_deps", "nltk_data", "phrase_bert_hf"):
        link = caches / name
        source = (args.v31_root / "caches" / name).resolve(strict=True)
        if not link.exists():
            link.symlink_to(source, target_is_directory=True)
        elif link.resolve() != source:
            raise ValueError(f"Unexpected cache for {name}")
    wait_gpu(args.v31_root / "queue.lock")
    result = subprocess.run([
        sys.executable, "-u", "-m", "scripts.run_v31_queue", "--stage", "1", "--resume",
        "--manifest", str(MANIFEST),
    ], cwd=ROOT, env={
        **os.environ, "OPD_RUN_ROOT": str(args.run_root), "OPD_MODEL_ROOT": str(args.model_root),
        "OPD_DATA_ROOT": str(args.data_root),
    })
    export_inscl(args.run_root, args.run_root / "numeric")
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
