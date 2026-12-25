"""Single GPU. Only a fully validated GREEN core can start the conditional cells."""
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
from scripts.v6.run import git
from scripts.v7.protocol import BASE, prepare, registration
from scripts.v7.report import generate


def revision():
    sha = git("rev-parse", "HEAD")
    if (git("merge-base", BASE, sha) != BASE or sha == BASE or
            git("status", "--porcelain", "--", "core", "baselines", "methods", "scripts", "configs", "tests")):
        raise RuntimeError("A clean registered revision is required")
    return sha


def status(out, state, **values):
    data = dict(utc=now(), status=state, controller=os.getpid(), **values)
    atomic_json(out/"status.json", data)
    print(data, flush=True)


def validate(item, assets, attempt, sha, stamp):
    from scripts.v7.audit_exchange import verify_plans
    row = item[0]
    cfg, counts = prepare(item, assets, attempt.parent, attempt, sha)
    if (yaml.safe_load((attempt/"effective.yaml").read_text()) != cfg or stamp["git_sha"] != sha
            or stamp["config_sha256"] != row["config_sha256"] or stamp["exit_code"] != 0):
        raise ValueError("Training signature drift")
    run = validate_v4(dict(cfg["v31"], counts=counts), attempt)
    snap = yaml.safe_load((run/"config_snapshot.yaml").read_text())
    for key in ("v7_method", "controlled_v7", "seed", "v31", "opsd", "lora", "model", "train", "replay", "paths"):
        if cfg[key] != snap[key]:
            raise ValueError("Worker signature drift in "+key)
    for sid in range(38):
        train = load(run/f"segment_{sid:03d}/train_metrics.json")
        if any(g["weight_decay"] != .01 for g in train["optimizer"]):
            raise ValueError("AdamW drift")
    verify_plans(run, row["method"], row["seed"])
    if not (run/"adapter/adapter_config.json").is_file():
        raise ValueError("Missing LoRA configuration")
    return run


def train(item, assets, out, sha, lock, done):
    row = item[0]
    rid = row["run_id"]
    work = out/"execution"/rid
    work.mkdir(parents=True, exist_ok=True)
    target = out/"runs"/rid
    if target.exists():
        return True
    # A finished worker awaiting validation must not be retrained.
    prior = sorted(work.glob("attempt_*"))
    last = prior[-1]/"attempt.json" if prior else None
    if last and last.is_file() and load(last).get("exit_code") == 0:
        attempt, stamp = last.parent, load(last)
    else:
        if len(prior) >= 3:
            raise RuntimeError("Two retries exhausted for "+rid)
        if subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid",
                                    "--format=csv,noheader"], text=True).strip():
            raise BlockingIOError("GPU occupied")
        attempt = work/f"attempt_{len(prior)+1:03d}"
        attempt.mkdir()
        cfg, _ = prepare(item, assets, work, attempt, sha)
        path = attempt/"effective.yaml"
        path.write_text(yaml.safe_dump(cfg))
        env = dict(os.environ, PYTHONHASHSEED=str(row["seed"]), OPD_RUN_ROOT=str(attempt),
                   RESULTS_ROOT=str(attempt), OPD_RUNS_DIR=str(attempt),
                   OPD_DATA_ROOT=str(assets/"benchmark/v4_order_b"), HF_HUB_OFFLINE="1",
                   TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
        clock = time.monotonic()
        stamp = dict(start=now(), git_sha=sha, config_sha256=row["config_sha256"],
                     method=row["method"], seed=row["seed"], retry=len(prior),
                     resumed=(work/"checkpoint.pt").is_file())
        atomic_json(attempt/"attempt.json", stamp)
        with (attempt/"worker.log").open("ab", buffering=0) as stream:
            child = subprocess.Popen([sys.executable, "-B", "-u", "-m", "core.trainer",
                                      "--config", str(path)], env=env, cwd=ROOT,
                                     stdout=stream, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),))
            status(out, "running", completed=done, run_id=rid, pid=child.pid,
                   attempt=attempt.name, resumed=stamp["resumed"], retry=len(prior))
            rc = child.wait()
        stamp.update(end=now(), exit_code=rc, wall_seconds=time.monotonic()-clock)
        atomic_json(attempt/"attempt.json", stamp)
        if rc:
            status(out, "interrupted", completed=done, run_id=rid, exit_code=rc, retry=len(prior))
            return False
    if revision() != sha:
        raise RuntimeError("Training revision changed")
    run = validate(item, assets, attempt, sha, stamp)
    seconds = sum(load(p).get("wall_seconds", 0) for p in work.glob("attempt_*/attempt.json"))
    atomic_json(run/"v7_complete.json", dict(stamp, wall_seconds=seconds,
                adapter_sha256=sha256(run/"adapter/adapter_model.safetensors")))
    target.symlink_to(run, target_is_directory=True)
    return True


def batch(items, assets, out, sha, lock, finished):
    # A failed worker yields to all independent pending cells before retry.
    pending = [item for item in items if item[0]["run_id"] not in finished]
    while pending:
        item = pending.pop(0)
        rid = item[0]["run_id"]
        if (out/"PAUSE").exists() or revision() != sha:
            status(out, "paused", completed=len(finished), next_run=rid)
            return False
        try:
            ok = train(item, assets, out, sha, lock, len(finished))
        except BlockingIOError:
            status(out, "paused", reason="GPU occupied", completed=len(finished))
            return False
        except Exception:
            traceback.print_exc()
            status(out, "validation_error", completed=len(finished), run_id=rid)
            continue
        if not ok:
            if len(list((out/"execution"/rid).glob("attempt_*"))) < 3:
                pending.append(item)
            continue
        status(out, "validating", completed=len(finished), run_id=rid)
        generate(out, out/"tables")
        finished.add(rid)
    return all(item[0]["run_id"] in finished for item in items)


def execute(assets, out, lock):
    items = registration()
    sha = revision()
    identity = out/"registration.json"
    record = dict(git_sha=sha, cells=[row for row, _, _ in items])
    if identity.exists() and load(identity) != record:
        raise RuntimeError("Refusing to mix registrations or training revisions")
    atomic_json(identity, record)
    (out/"runs").mkdir(exist_ok=True)
    finished = set()
    for row, _, _ in items:
        marker = out/"runs"/row["run_id"]/"v7_complete.json"
        if marker.exists():
            stamp = load(marker)
            if stamp["git_sha"] != sha or stamp["config_sha256"] != row["config_sha256"]:
                raise RuntimeError("Inconsistent completed run")
            finished.add(row["run_id"])
    if finished:
        generate(out, out/"tables")
    status(out, "checking_assets", completed=len(finished))
    check_inputs({r["source"]: (cfg, ref) for r, cfg, ref in items}, assets)
    for cells in (items[:12], items[12:]):
        if not batch(cells, assets, out, sha, lock, finished):
            if load(out/"status.json")["status"] != "paused":
                status(out, "manual_review", completed=len(finished), decision="BLOCKED", auto_continue=False)
            return
        decision = generate(out, out/"tables")
        if not decision["core_green"]:
            break
        if len(finished) == 12:
            atomic_json(out/"core_green.json", decision)
            print("Verified GREEN. Running the three preregistered Random-Swap controls.", flush=True)
    result = generate(out, out/"tables", require_complete=True)
    status(out, "manual_review", completed=len(finished), decision=result["decision"], auto_continue=False)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    out = args.out.resolve()
    if out.is_relative_to(ROOT):
        cli.error("Keep private outputs outside the repository")
    out.mkdir(parents=True, exist_ok=True)
    with (out/"queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            execute(args.assets.resolve(), out, lock)
        except BaseException:
            status(out, "blocked", auto_continue=False, error=traceback.format_exc().splitlines()[-1])
            raise


if __name__ == "__main__":
    main()
