"""Run the frozen grid sequentially. Only one child can hold the GPU."""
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
from scripts.reproduce import ROOT, load
from scripts.run_v4 import validate_v4
from scripts.v6.run import git
from scripts.v6_final.protocol import (BASE, TRAIN6, check_inputs, directory, eval_cells, prepare,
                                       registration, require)
from scripts.v6_final.fresh import load_locked


def revision():
    head = git("rev-parse", "HEAD")
    require(head != BASE and git("merge-base", BASE, head) == BASE and
            not git("status", "--porcelain", "--", "methods", "baselines", "core",
                    "scripts", "tests", "configs"), "Use the clean registered training checkout")
    return head


def failure(rc, log):
    if rc == 0:
        return None
    with log.open("rb") as f:
        f.seek(max(0, f.seek(0, 2) - 24000))
        tail = f.read().decode(errors="replace").lower()
    if "outofmemoryerror" in tail or "cuda out of memory" in tail:
        return "oom"
    if rc in (-9, -15, 137, 143) or any(s in tail for s in
            ("input/output error", "resource temporarily unavailable", "device is busy",
             "interrupted system call", "temporarily unavailable", "stale file handle")):
        return "transient"
    return "nontransient"


def source_run(assets, out, rid):
    return (assets/"runs/v6/phase1" if rid.startswith("v6_") else out)/"runs"/rid


def attempt_plan(work):
    """Disallow automatic retries for model/protocol errors and successes."""
    attempts = sorted(work.glob("attempt_*"))
    for attempt in attempts:
        path = attempt/"attempt.json"
        if not path.exists() or "exit_code" not in load(path):
            # The advisory lock proves that no previous worker can still be writing.
            stamp = load(path) if path.exists() else {}
            atomic_json(path, dict(stamp, end=now(), exit_code=-9, reason="interrupted",
                                   wall_seconds=stamp.get("wall_seconds", 0)))
    if attempts:
        last = attempts[-1]
        stamp = load(last/"attempt.json")
        if stamp["exit_code"] == 0:
            return last, stamp
        if stamp.get("reason") not in ("transient", "oom", "interrupted") or len(attempts) >= 3:
            raise RuntimeError("Non-retriable or exhausted worker attempts")
    return work/f"attempt_{len(attempts)+1:03d}", None


class Queue:
    def __init__(self, assets, out, lock):
        self.assets, self.out, self.lock = assets, out, lock
        self.sha = revision()
        self.done = self.evaluated = 0
        self.failures = []

    def status(self, status, **fields):
        payload = dict(utc=now(), controller=os.getpid(), status=status, git_sha=self.sha,
                       completed=self.done, evaluations=self.evaluated, failed=len(self.failures),
                       auto_continue=status not in ("completed", "completed_with_errors", "blocked", "paused"),
                       **fields)
        print(payload, flush=True)
        atomic_json(self.out/"status.json", payload)

    def launch(self, row, work, configure, mode=None):
        work.mkdir(parents=True, exist_ok=True)
        rid = row["run_id"]
        fields = dict(run_id=rid, seed=row["seed"], method=row["method"], order=row["order"],
                      batch=row.get("batch"), backbone=row["backbone"], mode=mode)
        while True:
            attempt, stamp = attempt_plan(work)
            if stamp is not None:
                require(stamp["git_sha"] == self.sha, "Revision drift")
                return attempt, stamp
            while subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid",
                                           "--format=csv,noheader"], text=True).strip():
                self.status("waiting_for_gpu", **fields)
                time.sleep(45)
            attempt.mkdir()
            cmd = configure(attempt)
            env = dict(os.environ, PYTHONHASHSEED=str(row["seed"]), OPD_RUN_ROOT=str(attempt),
                       RESULTS_ROOT=str(attempt), OPD_RUNS_DIR=str(attempt),
                       OPD_DATA_ROOT=str(directory(self.assets, row["order"])),
                       HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
            log = attempt/"worker.log"
            start = time.monotonic()
            info = dict(**fields, attempt=attempt.name, retry=int(attempt.name[-3:])-1,
                        resumed=(work/"checkpoint.pt").is_file() or bool(mode and attempt.name != "attempt_001"))
            stamp = dict(info, git_sha=self.sha, start=now(), config_sha256=row.get("config_sha256"))
            atomic_json(attempt/"attempt.json", stamp)
            with log.open("ab", buffering=0) as stream:
                proc = subprocess.Popen([sys.executable, "-B", "-u", "-m", *cmd], env=env, cwd=ROOT,
                                        stdout=stream, stderr=subprocess.STDOUT,
                                        pass_fds=(self.lock.fileno(),))
                self.status("evaluating" if mode else "running", pid=proc.pid, **info)
                rc = proc.wait()
            stamp.update(end=now(), exit_code=rc, reason=failure(rc, log),
                         wall_seconds=time.monotonic()-start)
            atomic_json(attempt/"attempt.json", stamp)
            if rc == 0:
                return attempt, stamp
            self.status("worker_error", **info, reason=stamp["reason"], exit_code=rc)
            if stamp["reason"] in ("oom", "transient"):
                time.sleep(15)

    def train(self, item):
        from scripts.v6_final.metrics import verify_run
        row, template, ref = item
        rid = row["run_id"]
        work, target = self.out/"execution"/rid, self.out/"runs"/rid

        def configure(attempt):
            cfg, _ = prepare(item, self.assets, work, attempt, self.sha)
            path = attempt/"effective.yaml"
            path.write_text(yaml.safe_dump(cfg))
            return ["core.trainer", "--config", str(path)]

        attempt, stamp = self.launch(row, work, configure)
        cfg, counts = prepare(item, self.assets, work, attempt, self.sha)
        require(stamp["config_sha256"] == row["config_sha256"] and stamp["run_id"] == rid and
                yaml.safe_load((attempt/"effective.yaml").read_text()) == cfg, "Configuration drift")
        run = validate_v4(dict(cfg["v31"], counts=counts), attempt)
        snap = yaml.safe_load((run/"config_snapshot.yaml").read_text())
        for k in ("model", "train", "opsd", "v31", "paths", "lora", "replay", "v6_method", "v6_final"):
            require(snap[k] == cfg[k], "Worker snapshot drift in "+k)
        require((run/"adapter/adapter_config.json").is_file(), "Missing adapter configuration")
        adapter = sha256(run/"adapter/adapter_model.safetensors")
        verify_run(run, row)
        require(revision() == self.sha, "Unexpected training revision change")
        marker = run/"v6_complete.json"
        elapsed = sum(load(p).get("wall_seconds", 0) for p in work.glob("attempt_*/attempt.json"))
        complete = dict(stamp, wall_seconds=elapsed, adapter_sha256=adapter)
        if marker.exists():
            require(load(marker) == complete, "Completed result drift")
        else:
            atomic_json(marker, complete)
        if not target.exists():
            target.symlink_to(run, target_is_directory=True)
        require(target.resolve() == run.resolve(), "Wrong completion link")
        self.done += 1
        self.status("verified", run_id=rid, batch=row["batch"], order=row["order"])

    def evaluate(self, row):
        from scripts.v6_final.fresh_eval import validate
        rid, mode = row["run_id"], row["mode"]
        run = source_run(self.assets, self.out, rid)
        stamp = load(run/"v6_complete.json")
        require(stamp["git_sha"] == (TRAIN6 if rid.startswith("v6_") else self.sha) and
                sha256(run/"adapter/adapter_model.safetensors") == stamp["adapter_sha256"],
                "Missing or altered adapter")
        dest = self.out/"fresh"/rid/mode
        work = self.out/"inference"/rid/mode

        def configure(attempt):
            return ["scripts.v6_final.fresh_eval", "--assets", str(self.assets), "--run", str(run),
                    "--out", str(dest), "--order", row["order"], "--backbone", row["backbone"], "--mode", mode]

        if not (dest/"complete.json").is_file():
            self.launch(row, work, configure, mode)
        validate(dest, run, row["order"], row["backbone"], mode)
        self.evaluated += 1
        self.status("evaluated", run_id=rid, mode=mode)

    def task(self, job, is_eval):
        if (self.out/"PAUSE").exists():
            self.status("paused")
            return False
        require(revision() == self.sha, "Checkout changed during execution")
        row = job if is_eval else job[0]
        try:
            if is_eval:
                self.evaluate(row)
            else:
                self.train(job)
        except Exception as e:
            traceback.print_exc()
            rec = dict(run_id=row["run_id"], mode=row.get("mode"), error=type(e).__name__, utc=now())
            self.failures.append(rec)
            with (self.out/"failure_events.jsonl").open("a") as f:
                import json
                print(json.dumps(dict(**rec, trace=traceback.format_exc())), file=f)
            self.status("failed", **{k:v for k,v in rec.items() if k != "utc"})
        return True

    def run(self, resume):
        items = registration()
        cells = eval_cells(items)
        signature = dict(git_sha=self.sha, training=[r for r, _, _ in items], evaluations=cells)
        registry = self.out/"registration.json"
        if registry.exists():
            require(resume and load(registry) == signature, "Use --resume with the registered checkout")
        else:
            atomic_json(registry, signature)
        (self.out/"runs").mkdir(exist_ok=True)
        self.status("checking_assets")
        check_inputs(self.assets)
        load_locked(self.assets)
        for item in items:
            if not self.task(item, False):
                return
        for row in cells:
            if not self.task(row, True):
                return
        self.status("completed" if (self.done, self.evaluated) == (51, 153) else "completed_with_errors",
                    failures=self.failures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    out = args.out.resolve()
    require(not out.is_relative_to(ROOT), "Keep private outputs outside Git")
    out.mkdir(parents=True, exist_ok=True)
    with (out/"queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        queue = Queue(args.assets.resolve(), out, lock)
        (out/"controller.pid").write_text(str(os.getpid())+"\n")
        try:
            queue.run(args.resume)
        except BaseException:
            queue.status("blocked", error=traceback.format_exc().splitlines()[-1])
            raise


if __name__ == "__main__":
    main()
