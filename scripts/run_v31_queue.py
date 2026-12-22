"""Execute the preregistered matrix using a recorded Git revision per attempt."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import signal
import sys
from datetime import datetime, timezone
from importlib.metadata import version

import yaml

ROOT = Path(__file__).resolve().parents[1]
STOP_AFTER_RUN = False
MANIFEST = ROOT / "experiments/v3_1/manifest.json"


def sha256(path):
    with path.open("rb") as handle:
        checksum = hashlib.sha256()
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def atomic_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def now():
    return datetime.now(timezone.utc).isoformat()


def file_manifest(root, *, include_merges=False):
    return {str(path.relative_to(root)): sha256(path) for path in sorted(root.iterdir())
            if path.is_file() and (path.suffix in {".json", ".safetensors", ".model"}
                                   or (include_merges and path.name == "merges.txt"))}


def revision_checkout(root, sha):
    checkout = root / "caches" / "executions" / sha
    if not checkout.is_dir():
        checkout.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "-C", str(ROOT), "worktree", "add", "--detach", str(checkout), sha], check=True)
    if git_head(checkout) != sha or git_dirty(checkout):
        raise RuntimeError(f"Training checkout changed: {checkout}")
    return checkout


def git_head(path):
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def git_dirty(path):
    return subprocess.check_output(
        ["git", "-C", str(path), "status", "--porcelain", "--untracked-files=no"], text=True,
    ).strip()


def expected_tasks(stream):
    return 19 if stream == "instrdialog" else 38


def validate_result(entry, attempt):
    if entry.get("version") == "v4":
        from scripts.run_v4 import validate_v4
        return validate_v4(entry, attempt)
    run = attempt / "runs" / entry["run_id"]
    metrics = json.loads((run / "final_metrics.json").read_text())["final"]
    for key in ("historical_accuracy", "learning_accuracy", "bwt"):
        if not isinstance(metrics.get(f"eval.{key}"), (int, float)):
            raise ValueError(f"Missing final metric {key}")
    count = expected_tasks(entry["stream"])
    for stage in range(count):
        folder = run / f"segment_{stage:03d}"
        values = json.loads((folder / "eval_metrics.json").read_text())
        if sorted(row["segment_id"] for row in values["extra"]["per_segment_accuracy"]) != list(range(stage + 1)):
            raise ValueError(f"Incomplete stage matrix at {stage}")
        training = json.loads((folder / "train_metrics.json").read_text())
        if training.get("batches", 0) <= 0:
            raise ValueError(f"No effective optimizer steps recorded at stage {stage}")
    return run


def request_stop(_signal, _frame):
    global STOP_AFTER_RUN
    STOP_AFTER_RUN = True


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("1", "2", "all"), default="all")
    parser.add_argument("--run-id")
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--resume", action="store_true", help="Start a new attempt, resuming a compatible stage checkpoint")
    args = parser.parse_args()
    signal.signal(signal.SIGUSR1, request_stop)
    root = Path(os.environ["OPD_RUN_ROOT"]).resolve()
    data_root = Path(os.environ["OPD_DATA_ROOT"]).resolve(strict=True)
    model_root = Path(os.environ["OPD_MODEL_ROOT"]).resolve(strict=True)
    for child in ("runs", "logs", "checkpoints", "caches", "paper_exports"):
        (root / child).mkdir(parents=True, exist_ok=True)
    with (root / "queue.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if git_dirty(ROOT):
            raise RuntimeError("Commit the tracked training code before starting registered runs")
        execute(root, data_root, model_root, args)


def execute(root, data_root, model_root, args, *, before_run=None, source_for=None):
    sha = git_head(ROOT)
    manifest = json.loads(args.manifest.read_text())
    if any(e.get("version") == "v4" for e in manifest):
        if before_run is None or args.stage not in ("1", "2") or any(
                str(e["stage"]) != args.stage for e in manifest):
            raise RuntimeError("v4 requires a single reviewed stage via scripts.run_v4")
    statuses_path = root / "status.json"
    statuses = json.loads(statuses_path.read_text()) if statuses_path.is_file() else {}
    known = {entry["run_id"] for entry in manifest}
    if args.run_id and args.run_id not in known:
        raise ValueError(f"Unknown registered run {args.run_id}")
    for entry in manifest:
        statuses.setdefault(entry["run_id"], {"status": "planned", "stage": entry["stage"], "attempts": []})
    atomic_json(statuses_path, statuses)
    model_files = file_manifest(model_root, include_merges=any(e.get('backbone') == 'qwen' for e in manifest))
    model_id = hashlib.sha256(json.dumps(model_files, sort_keys=True).encode()).hexdigest()
    if not model_files or not any(name.endswith(".safetensors") for name in model_files):
        raise ValueError("The registered run requires the local unquantized safetensors model")
    atomic_json(root / "caches/model_files.json", model_files)
    if args.stage == "2" and any(statuses[entry["run_id"]]["status"] in {"planned", "running"}
                                  for entry in manifest if entry["stage"] == 1):
        raise RuntimeError("Finish the initial phase-one queue before starting phase two")
    for entry in sorted(manifest, key=lambda item: (item["stage"], item["experiment_group"].endswith("extension"))):
        if STOP_AFTER_RUN:
            break
        run_id = entry["run_id"]
        if args.run_id and args.run_id != run_id or args.stage != "all" and int(args.stage) != entry["stage"]:
            continue
        status = statuses[run_id]
        if status["status"] == "running" and status["attempts"] and args.resume:
            previous = status["attempts"][-1]
            try:
                completed = validate_result(entry, Path(previous["attempt_dir"]))
            except (OSError, KeyError, ValueError, TypeError):
                pid = previous.get("pid")
                if pid:
                    stat = Path(f"/proc/{pid}/stat")
                    if stat.is_file() and stat.read_text().rsplit(")", 1)[1].split()[0] != "Z":
                        raise RuntimeError(f"Previous training process is still live: {pid}")
            else:
                status.update(status="completed", result_dir=str(completed))
                previous.update(end_time=now(), recovered_completion=True)
                atomic_json(statuses_path, statuses)
        if status["status"] == "completed" or status["status"] in {"failed", "blocked", "running"} and not args.resume:
            continue
        if entry.get("version") == "v4":
            before_run(entry, manifest, statuses)
            if source_for is not None:
                source = source_for(entry)
                if git_dirty(source):
                    raise RuntimeError("Uncommitted changes in selected training source")
                sha = git_head(source)
            from scripts.run_v4 import wait_for_device
            wait_for_device(root)
        config_file = ROOT / entry["config"]
        if sha256(config_file) != entry["config_sha256"]:
            raise RuntimeError(f"Registered configuration changed: {config_file}")
        cfg = yaml.safe_load(config_file.read_text())
        dataset = data_root / entry["stream"] / cfg["paths"]["processed_stream_file"]
        data_id = sha256(dataset)
        if entry.get("version") == "v4" and (entry["data_sha256"] != data_id or
                entry["model_sha256"] != model_id or entry["git_sha"] != sha):
            raise RuntimeError("v4 input or code differs from registration")
        checkpoint = root / "checkpoints" / f"{run_id}.pt"
        if checkpoint.is_file() and not status["attempts"]:
            raise RuntimeError(f"Checkpoint has no recorded execution provenance: {checkpoint}")
        exec_sha = status["attempts"][-1]["git_sha"] if checkpoint.is_file() else sha
        if source_for is not None and exec_sha != entry["git_sha"]:
            raise ValueError("Cannot transfer a checkpoint between training revisions")
        checkout = revision_checkout(root, exec_sha)
        gradient_checkpointing = bool(cfg["v31"].get("gradient_checkpointing") or
            status["attempts"] and (
                status["attempts"][-1].get("oom") or status["attempts"][-1].get("gradient_checkpointing")
            )
        )
        while True:
            attempt = root / "runs" / run_id / "attempts" / f"{len(status['attempts'])+1:03d}"
            attempt.mkdir(parents=True)
            cfg["paths"]["results_dir"] = str(attempt)
            cfg["paths"]["processed_stream_dir"] = str(dataset.parent)
            cfg["model"]["hf_model_name_or_path"] = str(model_root)
            cfg["output"]["v31_checkpoint"] = str(checkpoint)
            cfg["v31"]["gradient_checkpointing"] = gradient_checkpointing
            identity = {**entry, "git_sha": exec_sha, "model_sha256": model_id, "data_sha256": data_id}
            cfg["v31"]["model_identity"] = model_id
            cfg["v31"]["execution_identity"] = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
            compiled = attempt / "effective_config.yaml"
            compiled.write_text(yaml.safe_dump(cfg, sort_keys=True))
            env = os.environ.copy()
            env.update(PYTHONHASHSEED=str(entry["seed"]), PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
            env["PYTHONPATH"] = str(checkout)
            if entry.get("version") == "v4":
                if cfg["v31"]["policy"] in {"inscl", "sers"}:
                    env["PYTHONPATH"] += os.pathsep + os.environ["OPD_INSCL_DEPS"]
            elif cfg["v31"]["policy"] == "inscl":
                env["PYTHONPATH"] += os.pathsep + str(root / "caches/inscl_deps")
                if cfg["v31"].get("tagging_protocol"):
                    env["PYTHONPATH"] += os.pathsep + str(root / "caches/inscl_json_deps")
                env["NLTK_DATA"] = str(root / "caches/nltk_data")
                env["HF_HOME"] = str(root / "caches/phrase_bert_hf")
                env["HF_HUB_OFFLINE"] = "1"
            command = [sys.executable, "-m", "core.trainer", "--config", str(compiled)]
            record = {
                **identity, "attempt_dir": str(attempt), "start_time": now(), "command": command,
                "effective_config_sha256": sha256(compiled), "resumed_checkpoint": checkpoint.is_file(),
                "python_hash_seed": env["PYTHONHASHSEED"], "gradient_checkpointing": gradient_checkpointing,
                "packages": {x: version(x) for x in ("torch", "transformers", "peft", "numpy", "PyYAML")},
            }
            if cfg["v31"].get("tagging_protocol"):
                record["tagging_protocol"] = cfg["v31"]["tagging_protocol"]
                record["package_lock_sha256"] = sha256(ROOT / "experiments/inscl_intent_json/requirements.txt")
            status["attempts"].append(record)
            status["status"] = "running"
            atomic_json(statuses_path, statuses)
            print(f"{now()} starting {run_id}, attempt {attempt.name}", flush=True)
            with (attempt / "console.log").open("w") as console:
                process = subprocess.Popen(command, cwd=checkout, stdout=console, stderr=subprocess.STDOUT, env=env)
                record["pid"] = process.pid
                atomic_json(statuses_path, statuses)
                ret = process.wait()
            record.update(end_time=now(), exit_code=ret)
            try:
                if ret:
                    with (attempt / "console.log").open("rb") as log:
                        log.seek(max(0, log.seek(0, os.SEEK_END) - 64 * 1024))
                        lines = log.read().decode(errors="replace").splitlines()
                    last = next((line[:1600] for line in reversed(lines) if "Error:" in line), f"exit {ret}")
                    raise RuntimeError(last)
                status["result_dir"] = str(validate_result(entry, attempt))
            except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
                error = str(exc)
                record["oom"] = "out of memory" in error.lower()
                status.update(status="blocked" if "InsCL tag validation" in error or "ModuleNotFoundError" in error
                              or "LookupError:" in error else "failed", reason=error)
            else:
                status["status"] = "completed"
                status.pop("reason", None)
            atomic_json(statuses_path, statuses)
            print(f"{now()} {run_id}: {status['status']}", flush=True)
            if entry.get("version") == "v4" and status["status"] == "completed":
                from scripts.run_v4 import export_summary
                export_summary(root, manifest, statuses)
            if not record.get("oom") or gradient_checkpointing or STOP_AFTER_RUN:
                break
            gradient_checkpointing = True
            print(f"{now()} retrying {run_id} with non-reentrant gradient checkpointing", flush=True)



if __name__ == "__main__":
    run()
