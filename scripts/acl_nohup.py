"""Supervise the approved ACL follow-up while leaving its pinned training tree untouched."""
from __future__ import annotations

from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

GROUPS = ("baselines", "extra_seeds", "qwen", "shuffled", "diagnostics")
POLL = 15


def read(path):
    return json.loads(path.read_bytes())


def approval(root):
    decision = read(root / "lambda_decision.json")
    review = read(root / "calibration_review.json")
    key = review.pop("review_digest")
    if key != hashlib.sha256(json.dumps(review, sort_keys=True, allow_nan=False).encode()).hexdigest():
        raise ValueError("Invalid calibration evidence")
    if decision["review_digest"] != key or decision["selected_lambda"] not in (.2, .5, 1.):
        raise ValueError("Approved calibration decision required")
    return decision


def queue_busy(root):
    with (root / "queue.lock").open("r") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False


def alive(pid):
    if not pid:
        return False
    result = subprocess.run(["ps", "-p", str(int(pid)), "-o", "stat="],
                            capture_output=True, text=True, check=False)
    return bool(result.stdout.strip()) and not result.stdout.strip().startswith("Z")


def progress(root, groups):
    completed, live = 0, []
    for group, expected in groups.items():
        path = root / group / "status.json"
        if not path.exists():
            continue
        states = read(path)
        if len(states) != expected:
            raise RuntimeError(f"Unexpected status size for {group}")
        for state in states.values():
            if state["status"] == "completed":
                completed += 1
            elif state["status"] == "running" and state["attempts"]:
                pid = state["attempts"][-1].get("pid")
                if alive(pid):
                    live.append(pid)
    return completed, live


def supervise(root, checkout, *, original=None, clora_source=None):
    plan = read(root / "plan.json")
    groups = {name: plan["groups"][name] for name in GROUPS}
    total = sum(groups.values())
    approved = approval(root)
    command = [sys.executable, "-B", "-u", "-m", "scripts.run_acl_main", "--followup",
               "--approve-calibration", approved["review_digest"],
               "--selected-lambda", str(approved["selected_lambda"])]
    expected = plan["git_sha"]
    if original is not None:
        command.extend(["--clora-recovery", str(original)])
        expected = read(root / "baselines/clora_amendment.json")["retry_sha"]
    if clora_source is not None:
        command.extend(["--slora-recovery", str(clora_source)])
        expected = read(root / "baselines/slora_amendment.json")["retry_sha"]
    log = root.parents[1] / "logs/acl_main_followup.log"
    last = None
    child = None
    failures = 0
    count = 0

    def note(state, **extra):
        nonlocal last
        payload = dict(state=state, supervisor_pid=os.getpid(), completed=count, total=total,
                       worker_pid=child.pid if child else None, **extra)
        if last != payload:
            last = payload
            record = {**payload, "utc": datetime.now(timezone.utc).isoformat()}
            path = root / "supervisor.json"
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(record, indent=2) + "\n")
            tmp.replace(path)
            print(json.dumps(record), flush=True)

    while True:
        count, live = progress(root, groups)
        if (root / "STOP_SUPERVISOR").exists():
            note("supervision_stopped")
            return 0
        if child is not None:
            code = child.poll()
            if code is None:
                note("running", trainer_pids=live)
                time.sleep(POLL)
                continue
            child = None
            if code == 0:
                # A manual SIGUSR1 on the controller asks to stop at a run boundary.
                note("completed" if count == total else "stopped_at_boundary", exit_code=code)
                return 0
            failures = 1 if count > before else failures + 1
            note("worker_exited", exit_code=code, consecutive_failures=failures)
            if failures >= 3:
                note("needs_attention", exit_code=code)
                return 1
            time.sleep(30 * failures)
            continue
        if queue_busy(root) or live:
            note("observing_existing_worker", trainer_pids=live)
        elif (root / "PAUSE").exists():
            note("paused")
        elif (count == total and (root / "report.json").is_file()
              and all(read(root / "report.json")["completed"].get(g) == n for g, n in groups.items())):
            note("completed")
            return 0
        else:
            sha = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
            if sha != expected or approval(root) != approved or read(root / "plan.json") != plan:
                raise RuntimeError("Pinned revision, plan or lambda decision changed")
            before = count
            with log.open("ab") as output:
                # The standard runner also takes a nonblocking exclusive queue lock.
                child = subprocess.Popen(command, cwd=checkout, stdin=subprocess.DEVNULL,
                                         stdout=output, stderr=subprocess.STDOUT, start_new_session=True,
                                         env={**os.environ, "PYTHONPATH": str(checkout)})
            note("launched", revision=sha)
        time.sleep(POLL)


def main():
    base = Path(os.environ["ACL_ROOT"]).resolve()
    root = base / "runs/acl_main"
    checkout = Path.cwd().resolve()
    if (not checkout.is_relative_to(base) or not root.resolve().is_relative_to(base)
            or Path(os.environ["OPD_RUN_ROOT"]).resolve() != base / "runs/v4"):
        raise ValueError("Run in the pinned project checkout with the Stage 1 environment")
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    with (root / "supervisor.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Supervisor already active", flush=True)
            return 0
        if len(sys.argv) == 1:
            return supervise(root, checkout)
        if len(sys.argv) == 3 and sys.argv[1] == "--clora-recovery":
            return supervise(root, checkout, original=Path(sys.argv[2]).resolve())
        if len(sys.argv) == 5 and sys.argv[1::2] == ["--clora-recovery", "--slora-recovery"]:
            return supervise(root, checkout, original=Path(sys.argv[2]).resolve(),
                             clora_source=Path(sys.argv[4]).resolve())
        raise ValueError("Expected optional ordered recovery flags and original checkout paths")


if __name__ == "__main__":
    raise SystemExit(main())
