"""Sequential, resumable 15-run controller. No later experimental phase exists here."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import yaml

from scripts.artifacts import atomic_json, now, sha256
from scripts.reproduce import ROOT, check_inputs, load
from scripts.run_v4 import validate_v4
from scripts.v6.protocol import BASE, prepare, registration
from scripts.v6.report import generate


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def clean_revision():
    sha = git("rev-parse", "HEAD")
    if (git("merge-base", BASE, sha) != BASE or sha == BASE
            or git("status", "--porcelain", "--", "core", "baselines", "methods",
                   "scripts", "configs", "tests")):
        raise RuntimeError("Training requires a clean, registered revision derived from v5")
    return sha


def update(out, state, **fields):
    payload = dict(utc=now(), state=state, controller=os.getpid(), **fields)
    print(payload, flush=True)
    atomic_json(out/"status.json", payload)


def train(item, assets, out, sha, lock, done):
    row = item[0]
    rid = row["run_id"]
    work = out/"execution"/rid
    work.mkdir(parents=True, exist_ok=True)
    target = out/"runs"/rid
    for retry in range(3):
        if clean_revision() != sha:
            raise RuntimeError("Source changed while running")
        if (out/"PAUSE").exists():
            return False
        if subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid",
                                    "--format=csv,noheader"], text=True).strip():
            raise RuntimeError("GPU occupied. No extra worker launched")
        attempt = work/f"attempt_{len(list(work.glob('attempt_*')))+1:03d}"
        attempt.mkdir()
        cfg, counts = prepare(item, assets, work, attempt, sha)
        path = attempt/"effective.yaml"
        path.write_text(yaml.safe_dump(cfg))
        env = dict(os.environ, PYTHONHASHSEED=str(row["seed"]), OPD_RUN_ROOT=str(attempt),
                   RESULTS_ROOT=str(attempt), OPD_RUNS_DIR=str(attempt),
                   OPD_DATA_ROOT=str(assets/"benchmark/v4_order_b"),
                   HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
        clock = time.monotonic()
        stamp = dict(start=now(), git_sha=sha, config_sha256=row["config_sha256"],
                     resumed=(work/"checkpoint.pt").is_file())
        atomic_json(attempt/"attempt.json", stamp)
        with (attempt/"worker.log").open("ab", buffering=0) as stream:
            child = subprocess.Popen([sys.executable, "-B", "-u", "-m", "core.trainer",
                                      "--config", str(path)], env=env, cwd=ROOT,
                                     stdout=stream, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),))
            update(out, "running", completed=done, run_id=rid, pid=child.pid, attempt=attempt.name,
                   resumed=stamp["resumed"])
            rc = child.wait()
        stamp.update(end=now(), exit_code=rc, wall_seconds=time.monotonic()-clock)
        atomic_json(attempt/"attempt.json", stamp)
        if rc:
            update(out, "interrupted", completed=done, run_id=rid, exit_code=rc)
            if retry == 2:
                raise RuntimeError(f"Training failed three times for {rid}. Inspect worker.log")
            time.sleep(15)
            continue
        run = validate_v4(dict(cfg["v31"], counts=counts), attempt)
        for sid in range(38):
            train_row = load(run/f"segment_{sid:03d}/train_metrics.json")
            if any(g["weight_decay"] != .01 for g in train_row["optimizer"]):
                raise ValueError("AdamW drift")
        if clean_revision() != sha:
            raise RuntimeError("Training source drift")
        adapter = run/"adapter/adapter_model.safetensors"
        if not (run/"adapter/adapter_config.json").exists():
            raise RuntimeError("Incomplete adapter")
        elapsed = sum(load(p).get("wall_seconds", 0) for p in work.glob("attempt_*/attempt.json"))
        atomic_json(run/"v6_complete.json", dict(stamp, adapter_sha256=sha256(adapter), wall_seconds=elapsed))
        # Keep paths in checkpoint and provenance valid. Publish only validated, complete attempts.
        target.symlink_to(run, target_is_directory=True)
        return True


def execute(assets, out, lock):
    items = registration()
    sha = clean_revision()
    identity = out/"registration.json"
    record = dict(git_sha=sha, cells=[row for row, _, _ in items])
    if identity.exists() and load(identity) != record:
        raise RuntimeError("Refusing to mix registrations or training revisions")
    atomic_json(identity, record)
    (out/"runs").mkdir(exist_ok=True)
    done = 0
    for index, (row, _, _) in enumerate(items):
        marker = out/"runs"/row["run_id"]/"v6_complete.json"
        if marker.exists():
            stamp = load(marker)
            if (stamp["git_sha"] != sha or stamp["config_sha256"] != row["config_sha256"]
                    or done != index):
                raise RuntimeError("Inconsistent completed run")
            done += 1
    if done:
        generate(out, out/"tables")
    if done < len(items):
        update(out, "checking_assets", completed=done)
        check_inputs({r["source"]: (cfg, ref) for r, cfg, ref in items}, assets)
    for item in items[done:]:
        if not train(item, assets, out, sha, lock, done):
            update(out, "paused", completed=done)
            return
        done += 1
        update(out, "validating", completed=done)
        # Check the new run now, refresh aggregate tables at every complete seed.
        if done % 5 == 0:
            generate(out, out/"tables", require_complete=(done == 15))
        else:
            from scripts.v6.report import _collect, signature
            row = item[0]
            _collect(out/"runs"/row["run_id"], row["code"], row["seed"], signature())
    update(out, "manual_review", completed=done, auto_continue=False)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    out = args.out.resolve()
    if out.is_relative_to(ROOT):
        cli.error("Keep checkpoints outside the repository")
    out.mkdir(parents=True, exist_ok=True)
    with (out/"queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            execute(args.assets.resolve(), out, lock)
        except BaseException:
            update(out, "blocked", error=traceback.format_exc().splitlines()[-1])
            raise


if __name__ == "__main__":
    main()
