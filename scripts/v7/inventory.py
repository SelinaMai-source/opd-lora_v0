"""Audit trusted local run artifacts. Publish commitment and totals only."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import yaml

from scripts.artifacts import atomic_json, sha256
from scripts.reproduce import MODELS, ROOT, data_file, load
from scripts.v7.protocol import prepare, registration
from scripts.v7.report import check
from scripts.v7.run import validate


def checkpoint(path, cfg, n=38):
    """Only use for locally generated, trusted torch checkpoints."""
    import torch
    state = torch.load(path, map_location="cpu", weights_only=False)
    method = state["method"]
    steps = 23 + 28*(n-1)
    check(state["config_id"] == cfg["v31"]["execution_identity"], "mismatched checkpoint")
    check([r["segment_id"] for r in state["rows"]] == list(range(n)), "checkpoint progression")
    check(all(len(method[k]) == n for k in ("_memories", "_holdouts", "_v7_monitor", "_v7_original_ids")),
          "missing state for resume")
    check(state["adapter_steps"] == {"default": steps} and state["lora"]
          and all(torch.isfinite(p).all() for p in state["lora"].values()), "adapter state")
    slots = state["optimizer"]["state"]
    check(len(slots) == len(state["lora"]) and all(int(v["step"]) == steps
          and torch.isfinite(v["exp_avg"]).all() and torch.isfinite(v["exp_avg_sq"]).all()
          for v in slots.values()), "optimizer state")
    check(all(k in state for k in ("python_rng", "numpy_rng", "torch_rng", "cuda_rng"))
          and len(state["cuda_rng"]) == 1, "missing random state")


def category(p):
    if p.name == "checkpoint.pt":
        return "checkpoint_with_optimizer"
    if p.name == "adapter_model.safetensors":
        return "adapter"
    if "eval_debug" in p.parts:
        return "predictions"
    if p.suffix == ".yaml" or p.name == "adapter_config.json":
        return "configuration"
    if p.suffix in (".log", ".jsonl"):
        return "logs"
    if p.name in ("train_metrics.json", "eval_metrics.json"):
        return "stage_metrics"
    return "other"


def collect(assets, root, dest, manifest):
    assets, root, manifest = (p.resolve() for p in (assets, root, manifest))
    check(not manifest.is_relative_to(ROOT) and not manifest.is_relative_to(root), "private manifest location")
    status, reg = load(root/"status.json"), load(root/"registration.json")
    items = registration()
    result = load(dest/"validation_report.json")
    decision = load(dest/"decision_summary.json")
    n = result["completed"]
    check(status["status"] == "manual_review" and status["auto_continue"] is False and
          status["completed"] == n == (15 if decision["core_green"] else 12)
          and status["decision"] == decision["decision"], "invalid controller stop")
    check(reg["cells"] == [row for row, _, _ in items] and reg["git_sha"] == result["git_sha"],
          "unexpected registration")
    check(set(p.name for p in (root/"runs").iterdir()) == {r["run_id"] for r in reg["cells"][:n]},
          "unexpected run set")
    for item in items[:n]:
        row = item[0]
        rid = row["run_id"]
        folder = (root/"runs"/rid).resolve()
        work, attempt = root/"execution"/rid, folder.parent.parent
        check(attempt.parent == work and (attempt/"worker.log").stat().st_size, "private run path")
        stamp = load(attempt/"attempt.json")
        check(0 <= stamp["retry"] <= 2 and stamp["seed"] == row["seed"]
              and stamp["method"] == row["method"], "attempt stamp")
        check(validate(item, assets, attempt, reg["git_sha"], stamp) == folder, "wrong run")
        cfg, _ = prepare(item, assets, work, attempt, reg["git_sha"])
        check(cfg == yaml.safe_load((attempt/"effective.yaml").read_text()), "configuration drift")
        checkpoint(work/"checkpoint.pt", cfg)

    records, sizes, counts = [], Counter(), Counter()

    def add(kind, alias, path, expected=None):
        size, fingerprint = path.stat().st_size, sha256(path)
        check(expected is None or fingerprint == expected, "input hash "+alias)
        records.append((kind, alias, size, fingerprint))
        sizes[kind] += size
        counts[kind] += 1

    model = assets/"models"/MODELS["llama"]
    for name, digest in load(ROOT/"configs/model_files.json")["llama"].items():
        add("model", "model/"+name, model/name, digest)
    data = data_file(assets, items[0][1])
    add("benchmark", "stream/order_b.json", data, items[0][2]["data_sha256"])
    add("benchmark", "stream/manifest.json", data.parent.parent/"manifest.json")
    for p in sorted((assets/"logs").glob("v7_*.log")):
        add("preflight", "preflight/"+p.name, p)
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        # runs/ is a view onto execution/ and tables/ is a derived export.
        if rel.parts[0] not in ("runs", "tables") and p.is_file():
            add(category(p), "experiment/"+rel.as_posix(), p)
    check(counts["adapter"] >= n and counts["checkpoint_with_optimizer"] >= n
          and counts["predictions"] >= 38*n, "missing private files")
    manifest.parent.mkdir(parents=True, exist_ok=True)
    temp = manifest.with_suffix(".partial")
    with temp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["category", "logical_name", "bytes", "sha256"])
        writer.writerows(records)
    temp.replace(manifest)
    out = dict(training_sha=reg["git_sha"], completed=n, decision=decision["decision"],
               status=status["status"], auto_continue=status["auto_continue"],
               per_file_manifest_sha256=sha256(manifest), files=len(records),
               total_bytes=sum(sizes.values()), categories={
                   k: dict(files=counts[k], bytes=sizes[k]) for k in sorted(counts)},
               checks=["input_hashes", "config_identity", "logged_exchange_and_prefix_assignment",
                       "adapter_hash", "checkpoint_state", "finite_adam_moments", "terminal_queue"])
    atomic_json(dest/"inventory.json", out)
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("assets", "root", "dest", "manifest"):
        cli.add_argument("--"+name, type=Path, required=True)
    print(json.dumps(collect(**vars(cli.parse_args())), indent=2))
