"""Refresh exports during a long experiment queue and optionally publish phase snapshots."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

from scripts.export_v31_results import ROOT, aggregate, export_zh
from scripts.export_v31_paper import export
from scripts.plot_v31_results import plot

TERMINAL = {"completed", "failed", "blocked"}


def git(directory, *args):
    return subprocess.check_output(["git", "-C", str(directory), *args], text=True).strip()


def publish(source, phase, directory):
    git(ROOT, "fetch", "origin", "v3")
    remote = git(ROOT, "rev-parse", "FETCH_HEAD")
    with tempfile.TemporaryDirectory(prefix="v31-publish-", dir=directory) as temporary:
        checkout = Path(temporary) / "checkout"
        git(ROOT, "worktree", "add", "--detach", str(checkout), remote)
        try:
            if not (checkout / "scripts/export_v31_results.py").exists():
                raise RuntimeError("v3 export scripts have not reached the remote branch")
            shutil.copytree(source, checkout / "results/v3_1", dirs_exist_ok=True)
            git(checkout, "add", "--", "results/v3_1")
            if not git(checkout, "diff", "--cached", "--name-only"):
                return remote
            git(checkout, "diff", "--cached", "--check")
            git(checkout, "commit", "-m", f"Publish the v3.1 phase {phase} results snapshot")
            revision = git(checkout, "rev-parse", "HEAD")
            git(checkout, "push", "origin", "HEAD:refs/heads/v3")
            remote_after = git(checkout, "ls-remote", "origin", "refs/heads/v3").split()[0]
            if revision != remote_after:
                raise RuntimeError(f"Remote v3 differs from the exported revision {revision}")
            return revision
        finally:
            git(ROOT, "worktree", "remove", str(checkout))


def watch(run_root, original, *, push, once):
    observed = None
    destination = run_root / "paper_exports"
    numeric = destination / "numeric"
    marker = run_root / "publication.json"
    published = json.loads(marker.read_text()) if marker.is_file() else {}
    while True:
        status = json.loads((run_root / "status.json").read_text())
        signature = {run_id: value["status"] for run_id, value in status.items()}
        if observed != signature:
            rows, three, five, effects, _evidence, display, coverage = aggregate(run_root, original, numeric)
            export_zh(run_root, rows, three, five, effects, display, coverage)
            plot(numeric)
            export(numeric, destination)
            print(json.dumps(coverage), flush=True)
            observed = signature
        phases_closed = [
            phase for phase in (1, 2)
            if sum(s["stage"] == phase and s["status"] in TERMINAL for s in status.values()) == {1: 36, 2: 62}[phase]
        ]
        for phase in phases_closed:
            if push and str(phase) not in published:
                try:
                    published[str(phase)] = publish(numeric, phase, run_root / "caches")
                except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
                    print(f"Phase {phase} publication pending: {exc}", flush=True)
                marker.write_text(json.dumps(published, indent=2) + "\n")
        if once or 2 in phases_closed and (not push or "2" in published):
            return
        time.sleep(45)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=os.environ.get("OPD_RUN_ROOT"), required="OPD_RUN_ROOT" not in os.environ)
    parser.add_argument("--original-v3c", type=Path, required=True)
    parser.add_argument("--push-phase-results", action="store_true")
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    watch(args.run_root, args.original_v3c, push=args.push_phase_results, once=args.once)
