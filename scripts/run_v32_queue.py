"""Run the registered v3.2 audit and staged full experiment queue."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from scripts.run_v3c_reproduction import wait_gpu
from scripts.v31_matrix import ROOT
from scripts.v32_matrix import DEST
from scripts.validate_v32_results import validate_diagnostics


def invoke(module, *args, env=None):
    subprocess.run([sys.executable, "-u", "-m", module, *map(str, args)], cwd=ROOT,
                   env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "previous", "frozen", "model-root", "data-root"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    gpu_args = ("--root", args.root, "--model-root", args.model_root, "--data-root", args.data_root)
    wait_gpu(args.root / "queue.lock")
    invoke("scripts.run_v32_diagnostics", *gpu_args, "--frozen", args.frozen)
    validate_diagnostics(args.root)
    wait_gpu(args.root / "queue.lock")
    invoke("scripts.run_v32_sdft_diagnostics", *gpu_args, "--previous", args.previous)
    for stage in ("1", "2"):
        wait_gpu(args.root / "queue.lock")
        invoke("scripts.run_v31_queue", "--stage", stage, "--resume", "--manifest", DEST / "manifest.json",
               env={**os.environ, "OPD_RUN_ROOT": str(args.root), "OPD_DATA_ROOT": str(args.data_root),
                    "OPD_MODEL_ROOT": str(args.model_root)})
        invoke("scripts.export_v32_results", "--run-root", args.root, "--previous", args.previous,
               "--output", args.root / "public")
    # The publisher is started separately and can verify partial as well as complete results.


if __name__ == "__main__":
    main()
