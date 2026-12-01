"""Recover the registered v3c runs and serialize frozen-source GPU reproductions."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import platform
import signal
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

import yaml

from scripts.run_v31_queue import expected_tasks, file_manifest, now, sha256
from scripts.v3c_matrix import all_runs, parse_name
from scripts.v3c_repro_instrument import atomic_json, hash_rows

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = json.loads((ROOT / "configs/v3c_reproduction/protocol.json").read_text())
REFERENCE = PROTOCOL["reference_commit"]
STOP = False


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def registered():
    rows = [
        {"original_run_id": name, "reproduction_run_id": name.replace("v3c_", "v3c_repro_", 1),
         "original_config": f"configs/{name}.yaml", **parse_name(name)}
        for name in all_runs()
    ]
    return sorted(rows, key=lambda row: row["letter"] == "U")


def original_recovery(roots):
    from scripts.export_v31_results import numeric_run

    rows = registered()
    known = {row["original_run_id"] for row in rows}
    candidates = {name: [] for name in known}
    for base in dict.fromkeys(p.resolve() for p in roots if p.is_dir()):
        for directory, subdirs, _ in os.walk(base):
            here = Path(directory)
            if here.name in known:
                candidates[here.name].append(here)
                subdirs.clear()
                continue
            subdirs[:] = [p for p in subdirs if p not in {
                ".git", "__pycache__", "caches", "assets", "conda_pkgs", "conda_envs",
                "eval_debug", "checkpoints", "benchmark", "data", "baselines",
            } and not p.startswith(("v31_", "v3c_repro_"))]

    for row in rows:
        name = row["original_run_id"]
        row.update({
            "original_source_commit": None, "has_final_metrics": False, "has_stage_metrics": False,
            "has_predictions": False, "has_checkpoints": False,
            "recovery_status": "requires_full_retraining", "required_action": "Run the frozen reference configuration",
            "original_path": None,
        })
        for path in dict.fromkeys(candidates[name]):
            final = path / "final_metrics.json"
            manifest = path / "run_manifest.json"
            if manifest.is_file():
                from_json = json.loads(manifest.read_text())
                row["original_source_commit"] = from_json.get("git_commit") or from_json.get("source_commit")
            row["has_final_metrics"] |= final.is_file()
            row["has_stage_metrics"] |= any(path.glob("segment_*/eval_metrics.json"))
            row["has_predictions"] |= any(path.glob("eval_debug/eval_segment*"))
            row["has_checkpoints"] |= any((path / "segment_adapters").glob("segment_*"))
            try:
                if json.loads(final.read_text()).get("run_id") != name:
                    continue
                numeric_run(path, row["stream"])
            except (OSError, KeyError, TypeError, ValueError):
                continue
            row.update(recovery_status="original_complete", required_action="Use original metrics",
                       original_path=str(path))
            break
    return rows


def environment():
    import torch
    from core.metrics_utils import _NLG_METRIC_LIBS

    packages = ("torch", "transformers", "peft", "numpy", "PyYAML", "accelerate", "safetensors",
                "huggingface_hub", "tokenizers", "tqdm")
    return {"python": platform.python_version(), "packages": {p: version(p) for p in packages},
            "torch_build": torch.__version__, "torch_cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
            "metric_libraries": _NLG_METRIC_LIBS, "original_metric_libraries": None}


def compiled_config(frozen, row, actual_id, dataset, model, attempt, checkpoint, identity, smoke=False):
    base = frozen / row["original_config"]
    cfg = yaml.safe_load(base.read_text())
    if cfg["baseline_name"] != "ce_opsd_replay" or cfg["seed"] != row["seed"]:
        raise ValueError(f"Unexpected reference config identity: {base.name}")
    cfg["paths"].update(processed_stream_dir=str(dataset.parent), results_dir=str(attempt))
    cfg["model"]["hf_model_name_or_path"] = str(model)
    cfg["output"]["run_name"] = actual_id
    count = expected_tasks(row["stream"])
    if smoke:
        cfg["data"]["max_segments"] = 2
        count = 2
    cfg["reproduction"] = {"checkpoint": str(checkpoint), "identity": identity, "expected_tasks": count}
    return cfg


def wait_gpu(queue_lock):
    while True:
        try:
            with queue_lock.open("a") as handle:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                busy = subprocess.check_output([
                    "nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader",
                ], text=True).strip()
                if not busy:
                    return
        except BlockingIOError:
            pass
        if STOP:
            raise SystemExit("Stop requested while waiting for the GPU")
        time.sleep(20)


def atomic_yaml(path, data):
    from scripts.v3c_repro_instrument import atomic_bytes
    atomic_bytes(path, yaml.safe_dump(data, allow_unicode=True, sort_keys=True).encode())


def validate_completed(result, actual_id, stream, smoke):
    from scripts.export_v31_results import numeric_run

    final = json.loads((result / "final_metrics.json").read_text())
    if final["run_id"] != actual_id:
        raise ValueError("Final metric run ID does not match the registered reproduction")
    numeric = numeric_run(result, stream, task_count=2 if smoke else None)
    if not all((result / "eval_debug" / f"eval_segment_{i:03d}.json.gz").is_file()
               for i in range(len(numeric["stages"]))):
        raise ValueError("Incomplete private stage prediction records")
    for i, info in enumerate(numeric["training"]):
        if info["batches"] <= 0 or info["presentations"] != info["n_current"] + info["n_replay_actual"]:
            raise ValueError(f"Invalid replay or optimizer audit for stage {i}")
    atomic_json(result / "numeric.json", numeric)


def attempt_run(row, state, args, model_files, execution_commit):
    from scripts.export_v3c_reproduction import export_run

    name = row["reproduction_run_id"]
    actual = f"smoke_{name}" if args.smoke else name
    attempts = args.root / ("smoke" if args.smoke else "runs") / actual / "attempts"
    checkpoint = attempts.parent / "resume.pt"
    config_path = args.frozen / row["original_config"]
    dataset = args.data_root / row["stream"] / yaml.safe_load(config_path.read_text())["paths"]["processed_stream_file"]
    status = state.setdefault(name, {"status": "planned", "attempts": []})
    last = status["attempts"][-1] if status["attempts"] else None
    if last:
        previous = Path(last["result_dir"])
        try:
            validate_completed(previous, actual, row["stream"], args.smoke)
        except (OSError, TypeError, KeyError, ValueError):
            if status["status"] == "complete":
                raise RuntimeError(f"Validated run later lost its artifacts: {name}")
        else:
            if not (previous / "run_metadata.json").is_file():
                pending_file = previous.parent.parent / "attempt_metadata.json"
                recovered = json.loads(pending_file.read_text())
                recovered.update(status="complete", recovered_completion=True, end_time=now(), exit_code=0)
                atomic_json(previous / "run_metadata.json", recovered)
                atomic_json(previous / "environment.json", args.environment)
            status.update(status="complete", result_dir=str(previous))
            export_run(previous, row, args.root / "numeric")
            atomic_json(args.state_path, state)
            checkpoint.unlink(missing_ok=True)
            return True

    metadata = {
        "source_run_id": row["original_run_id"], "actual_run_id": actual,
        "reference_commit": REFERENCE, "actual_execution_commit": execution_commit,
        "original_source_commit": row["original_source_commit"], "seed": row["seed"],
        "training_protocol_id": PROTOCOL["training_protocol_id"],
        "evaluation_protocol_id": PROTOCOL["evaluation_protocol_id"],
        "reference_config_sha256": sha256(config_path),
        "dataset_sha256": sha256(dataset), "model_and_tokenizer_files": model_files,
        "instrumentation_sha256": sha256(ROOT / "scripts/v3c_repro_instrument.py"),
        "resume_implementation_sha256": sha256(ROOT / "core/v31_state.py"),
        "checkpoint_retention": PROTOCOL["checkpoint_retention"], "smoke": args.smoke,
    }
    identity = hash_rows({k: v for k, v in metadata.items() if k != "actual_execution_commit"})
    attempt = attempts / f"{len(status['attempts'])+1:03d}"
    attempt.mkdir(parents=True)
    cfg = compiled_config(args.frozen, row, actual, dataset, args.model_root, attempt, checkpoint, identity, args.smoke)
    launcher = "v3c_repro_instrument.py"
    if args.cpu_offload_stage:
        launcher = "v3c_repro_offload.py"
        cfg["reproduction"]["cpu_offload_stages"] = sorted(set(args.cpu_offload_stage))
        metadata.update(cpu_offload_stages=cfg["reproduction"]["cpu_offload_stages"],
                        offload_launcher_sha256=sha256(ROOT / "scripts" / launcher))
    config = attempt / "effective_config.yaml"
    atomic_yaml(config, cfg)
    (attempt / "reference_config.yaml").write_bytes(config_path.read_bytes())
    result = attempt / "runs" / actual
    command = [sys.executable, str(ROOT / "scripts" / launcher), str(args.frozen), "--config", str(config)]
    metadata.update(start_time=now(), command=command, effective_config_sha256=sha256(config),
                    resumed_checkpoint=checkpoint.is_file(), status="running")
    atomic_json(attempt / "attempt_metadata.json", metadata)
    record = {"result_dir": str(result), "start_time": metadata["start_time"]}
    status["attempts"].append(record)
    status.update(status="running")
    atomic_json(args.state_path, state)
    print(f"{now()} starting {actual} attempt {attempt.name}", flush=True)
    with (attempt / "console.log").open("w") as log:
        returncode = subprocess.run(command, cwd=args.frozen, stdout=log, stderr=subprocess.STDOUT, env={
            **os.environ, "PYTHONHASHSEED": str(row["seed"]), "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUNBUFFERED": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "OPD_V3C_SMOKE_STOP_AFTER": str(args.smoke_stop_after) if args.smoke_stop_after else "",

        }).returncode
    metadata.update(end_time=now(), exit_code=returncode, status="failed")
    result.mkdir(parents=True, exist_ok=True)
    atomic_json(result / "environment.json", args.environment)
    atomic_json(result / "run_metadata.json", metadata)
    try:
        if returncode:
            raise ValueError(f"Trainer exited with {returncode}; see attempt console.log")
        validate_completed(result, actual, row["stream"], args.smoke)
        if checkpoint.exists():
            metadata["final_resume_checkpoint_sha256"] = sha256(checkpoint)
        metadata["status"] = "complete"
        atomic_json(result / "run_metadata.json", metadata)
        export_run(result, row, args.root / "numeric")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        status.update(status="failed", reason=str(exc))
    else:
        status.update(status="complete", result_dir=str(result))
        status.pop("reason", None)
    record.update(end_time=metadata["end_time"], exit_code=returncode)
    atomic_json(args.state_path, state)
    if status["status"] == "complete":
        checkpoint.unlink(missing_ok=True)
    print(f"{now()} {actual} {status['status']}", flush=True)
    return status["status"] == "complete"


def main():
    from scripts.export_v3c_reproduction import export_all

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--original-root", type=Path, action="append", default=[])
    parser.add_argument("--v31-root", type=Path, required=True)
    parser.add_argument("--run-id")
    parser.add_argument("--recover-only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-stop-after", type=int, choices=[1])
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--cpu-offload-stage", action="append", type=int, default=[],
                        help="Store autograd tensors on CPU during this one-based stage; repeatable")
    args = parser.parse_args()
    if git(args.frozen, "rev-parse", "HEAD") != REFERENCE or git(args.frozen, "status", "--porcelain"):
        parser.error("Expected a clean detached reference worktree")
    args.root.mkdir(parents=True, exist_ok=True)
    roots = [*args.original_root, args.v31_root.parent, ROOT / "results", Path("/tmp")]
    roots.extend(Path(os.environ[k]) for k in ("OPD_RUN_ROOT", "OPD_V3C_RUNS", "OPD_RUNS_DIR") if os.environ.get(k))
    manifest = original_recovery(roots)
    atomic_json(args.root / "recovery_manifest.json", manifest)
    if args.recover_only:
        export_all(args.root)
        return
    if args.run_id and args.run_id not in {row["original_run_id"] for row in manifest}:
        parser.error("Unregistered original run ID")
    if args.cpu_offload_stage:
        row = next((row for row in manifest if row["original_run_id"] == args.run_id), None)
        if row is None:
            parser.error("Specify the run receiving CPU offload with --run-id")
        stage_count = 2 if args.smoke else expected_tasks(row["stream"])
        if any(stage < 1 or stage > stage_count for stage in args.cpu_offload_stage):
            parser.error(f"CPU offload stage must be between 1 and {stage_count}")
    args.state_path = args.root / ("smoke_status.json" if args.smoke else "status.json")
    args.environment = environment()
    if not args.environment["gpu"]:
        parser.error("CUDA device unavailable")
    if args.smoke and not args.run_id:
        parser.error("Specify one registered identity for the smoke test")
    if args.smoke_stop_after and not args.smoke:
        parser.error("A simulated interruption is supported only for smoke tests")
    signal.signal(signal.SIGUSR1, request_stop)
    with (args.root / "queue.lock").open("a") as queue:
        fcntl.flock(queue, fcntl.LOCK_EX | fcntl.LOCK_NB)
        before = args.state_path
        state = json.loads(before.read_text()) if before.is_file() else {}
        model_files = file_manifest(args.model_root)
        if not any(filename.endswith(".safetensors") for filename in model_files):
            parser.error("No model weights found")
        execution_commit = git(ROOT, "rev-parse", "HEAD")
        atomic_json(args.root / "environment.json", args.environment)
        for row in manifest:
            if STOP:
                break
            if args.run_id and row["original_run_id"] != args.run_id:
                continue
            if row["recovery_status"] == "original_complete":
                continue
            row_state = state.get(row["reproduction_run_id"], {})
            if row_state.get("status") == "complete":
                continue
            if row_state.get("status") == "failed" and not args.retry_failed:
                continue
            wait_gpu(args.v31_root / "queue.lock")
            if not attempt_run(row, state, args, model_files, execution_commit) and args.smoke:
                raise SystemExit(1)
            if not args.smoke:
                export_all(args.root)


def request_stop(_signal, _frame):
    global STOP
    STOP = True


if __name__ == "__main__":
    main()
