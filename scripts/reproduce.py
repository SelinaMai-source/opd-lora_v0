"""Expand the exact registered YAMLs and optionally replay selected paper runs."""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import yaml

from scripts import acl_plan, run_v4
from scripts.artifacts import atomic_json, sha256
from scripts.v4_review import digest

ROOT = Path(__file__).resolve().parents[1]
STREAMS = {
    "instrdialog": {"path": "citb_cl_dialogue_tasks_train50_eval50_multiref.json"},
    "instrdialogpp": {"path": "citb_cl_38_random_tasks_train50_eval50_multiref.json"},
}
MODELS = {"llama": "Meta-Llama-3.1-8B-Instruct", "qwen": "Qwen2.5-7B-Instruct",
          "simcse": "sup-simcse-roberta-base"}


def load(path):
    return json.loads(path.read_bytes())


def specifications():
    for row in run_v4.first_stage():
        stream = row["stream"]
        yield run_v4.config(row["method_id"], stream, row["seed"], STREAMS[stream]["path"])
    for group in acl_plan.GROUPS:
        yield from acl_plan.configs(group, STREAMS, selected_lambda=0.2)
    for cfg in acl_plan.configs("shuffled", STREAMS, selected_lambda=0.2):
        p = cfg["v31"]
        if p["method_id"] == "sddr_replay" and p["stream"] == "instrdialogpp":
            rid = p["run_id"].replace("_shuffled_", "_cap3_")
            cfg["output"]["run_name"] = rid
            p.update(run_id=rid, experiment_group="cap3")
            cfg["replay"]["sddr_task_cap"] = 3
            yield cfg


def catalog():
    """Reject even incidental template drift before running a model."""
    refs = load(ROOT / "configs/registrations.json")
    files = load(ROOT / "configs/model_files.json")
    entries = {}
    for cfg in specifications():
        proto = cfg["v31"]
        rid = proto["run_id"]
        ref = refs[rid]
        raw = yaml.safe_dump(cfg, sort_keys=False).encode()
        if rid in entries or hashlib.sha256(raw).hexdigest() != ref["config_sha256"]:
            raise ValueError(f"Duplicate or changed config {rid}. Check the template and PyYAML version.")
        if digest(files[proto["backbone"]]) != ref["model_sha256"]:
            raise ValueError(f"Model manifest mismatch for {rid}")
        entries[rid] = (cfg, ref)
    if set(entries) != set(refs) or len(entries) != 173:
        raise ValueError("Incomplete paper matrix")
    return entries


def export_configs(entries, output):
    for rid, (cfg, reg) in entries.items():
        folder = output / reg["group"]
        folder.mkdir(parents=True, exist_ok=True)
        dest = folder / (rid + ".yaml")
        if dest.exists():
            if sha256(dest) != reg["config_sha256"]:
                raise FileExistsError(dest)
        else:
            dest.write_bytes(yaml.safe_dump(cfg, sort_keys=False).encode())


def data_file(root, cfg):
    subdir = "v4_order_b" if cfg["v31"]["order_seed"] is not None else "v4"
    return root / "benchmark" / subdir / cfg["v31"]["stream"] / cfg["paths"]["processed_stream_file"]


def check_inputs(entries, root):
    files = load(ROOT / "configs/model_files.json")
    inputs = {}
    for cfg, ref in entries.values():
        source = data_file(root, cfg)
        if inputs.setdefault(source, ref["data_sha256"]) != ref["data_sha256"]:
            raise ValueError(f"Conflicting input hashes for {source}")
        backbones = [cfg["v31"]["backbone"]]
        if cfg["v31"]["policy"] == "sers":
            backbones.append("simcse")
        for key in backbones:
            for name, fingerprint in files[key].items():
                inputs[root / "models" / MODELS[key] / name] = fingerprint
    for path, expected in inputs.items():
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"Missing or changed asset {path}")
    print(f"Checked {len(inputs)} files for {len(entries)} runs.", flush=True)


def train_one(cfg, ref, root, out):
    """Run in a fresh process with a fixed interpreter hash seed per experiment."""
    cfg = deepcopy(cfg)
    p = cfg["v31"]
    rid = p["run_id"]
    if (out / "runs" / rid).exists():
        raise FileExistsError(f"Use a new output directory for {rid}")
    source = data_file(root, cfg)
    spec = load(source.parent.parent / "manifest.json")["streams"][p["stream"]]
    if spec["sha256"] != ref["data_sha256"]:
        raise ValueError(f"Wrong stream manifest for {rid}")
    counts = [task["eval_count"] for task in spec["tasks"]]
    cfg["model"]["hf_model_name_or_path"] = str(root / "models" / MODELS[p["backbone"]])
    cfg["paths"].update(results_dir=str(out), processed_stream_dir=str(source.parent))
    # Only five long-stream cells used the compact masked-CE retry implementation.
    p.update(execution_identity=digest(ref), model_identity=ref["model_sha256"],
             compact_ce=ref["source"] in {"compact-clora", "compact-slora"})
    workspace = out / "execution" / rid
    workspace.mkdir(parents=True, exist_ok=False)
    cfg["output"]["v31_checkpoint"] = str(workspace / "checkpoint.pt")
    compiled = workspace / "effective_config.yaml"
    compiled.write_text(yaml.safe_dump(cfg))
    env = dict(os.environ, ACL_ROOT=str(root), OPD_RUN_ROOT=str(out), PYTHONHASHSEED=str(p["seed"]),
               PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
               OPENBLAS_NUM_THREADS="2", NUMEXPR_NUM_THREADS="2",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    subprocess.run([sys.executable, "-u", "-m", "core.trainer", "--config", str(compiled)],
                   env=env, cwd=ROOT, check=True)
    entry = dict(p, counts=counts, **ref)
    result = run_v4.validate_v4(entry, out)
    atomic_json(result / "registration.json", entry)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["list", "export", "check", "train"])
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--group", choices=["stage1", *acl_plan.GROUPS, "cap3", "all"])
    choice.add_argument("--run-id")
    parser.add_argument("--assets", type=Path, default=Path("."), help="Parent of benchmark/ and models/")
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    if args.action == "train" and not (args.group or args.run_id):
        parser.error("Training requires an explicit --run-id or --group")
    entries = {k: v for k, v in catalog().items() if
               (not args.run_id or k == args.run_id) and args.group in (None, "all", v[1]["group"])}
    if not entries:
        parser.error("Run ID does not occur in the experiment catalog")
    if args.action == "list":
        for rid, (_, ref) in entries.items():
            print(ref["group"], rid, sep="\t")
    elif args.action == "export":
        export_configs(entries, args.output.resolve())
        print(f"Verified and exported {len(entries)} configurations.")
    else:
        check_inputs(entries, args.assets.resolve())
        if args.action == "train":
            for cfg, ref in entries.values():
                train_one(cfg, ref, args.assets.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
