"""Register, validate, run and aggregate the v4 Fixed56 queue (one GPU at a time)."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import statistics as stats
import subprocess
import time

import yaml
from scripts import run_v31_queue as engine

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (456, 789, 42)
STREAMS = ("instrdialog", "instrdialogpp")
TEMPLATE = ROOT / "configs/v3_2/fixed56_compat_uniform/v32_compat_uniform_rho20_fixed56_ce_opsd_instrdialog_seed456.yaml"
# Group 5 is split up front. Never select a different winning scope per stream.
PHASE0 = {
    "sddr_replay": ("fixed_sddr", .2, "compat_replay", .5),
    "sddr_current_replay": ("fixed_sddr", .2, "current_compat_replay", .5),
    "sddr_ce": ("fixed_sddr", 0., "all", 1.),
    "u_ce": ("fixed_compat_uniform", 0., "all", 1.),
    "r_ce": ("fixed_random", 0., "all", 1.),
    "sddr_vanilla": ("fixed_sddr", .2, "all", 1.),
}
ADAPTATIONS = ("inscl", "clora", "forever", "kpig", "sdft", "slora", "sers",
               "gorp", "parsp", "gainlora", "treelora", "saber")
CONTROLS = ("pgdr_opsd", "r_opsd", "u_opsd", "sft", "opsd", "ewc", "agem")
# The task identity and adapter budget differ for these supplementary runs.
SUPPLEMENTARY = {"saber": "oracle_task_id", "treelora": "oracle_task_id",
                 "gainlora": "routed_adapters"}
FIELDS = ("seen_avg_score", "historical_accuracy", "learning_accuracy", "bwt", "diagonal_drop")


def options(name):
    if name in PHASE0:
        return PHASE0[name]
    if name in {"r_opsd", "u_opsd"}:
        return ("fixed_random" if name == "r_opsd" else "fixed_compat_uniform", .2, "all", 1.)
    if name not in CONTROLS + ADAPTATIONS:
        raise ValueError(name)
    return (name, .2 if name in {"opsd", "pgdr_opsd"} else 0., "all", 1.)


def config(name, stream, seed, filename):
    cfg = yaml.safe_load(TEMPLATE.read_text())
    policy, weight, scope, temp = options(name)
    rid = f"v4_{name}_{stream}_seed{seed}"
    external = name not in PHASE0 and name not in {"r_opsd", "u_opsd"}
    cfg.update(seed=seed, experiment_name=name, baseline_name=name if external else "ce_opsd_replay")
    cfg["model"]["device"] = "cuda"
    cfg["paths"].update(processed_stream_file=filename, processed_stream_dir="${OPD_DATA_ROOT}/"+stream)
    cfg["output"].update(run_name=rid, save_final_adapter=False)
    cfg["opsd"].update(gate_scope=scope, rollout_temperature=temp, max_length_ratio=4.)
    cfg["ce_opsd"]["lambda_opsd"] = weight
    cfg["train"]["weight_decay"] = .01  # AdamW default actually used by LoRAWrapper
    cfg["replay"].update(strategy={"fixed_random":"random", "fixed_compat_uniform":"compat_uniform",
                                  "fixed_sddr":"sddr"}.get(policy, "true_prototype"),
                         sddr_tau=.1, sddr_epsilon=.25, k=10)
    # GainLoRA chooses one route per call. Isolate queries to avoid peer-dependent predictions.
    cfg["eval"].update(eval_batch_size=1 if name == "gainlora" else 8,
                       examples_per_task=50, schedule="diagonal_final")
    cfg["eval_normalization"]["enable_infer_token_audit"] = False
    cfg["v31"].update(run_id=rid, version="v4", policy=policy, external=external,
                      stream=stream, seed=seed, stage=1 if name in PHASE0 else 2,
                      condition=name, method_id=name, gradient_checkpointing=True,
                      comparison_group=SUPPLEMENTARY.get(name, "shared_backbone"),
                      experiment_group="phase0" if name in PHASE0 else "baselines",
                      training_protocol_id="v4_fixed56_45_start",
                      evaluation_protocol_id="v4_citb_heldout_cap50_diagonal_final")
    if name == "inscl":
        cfg["v31"]["tagging_protocol"] = "inscl_intent_json_v1"
    return cfg


def register(root, data, model):
    directory = root / "registered"
    directory.mkdir(parents=True, exist_ok=True)
    revision = engine.git_head(ROOT)
    model_hashes = engine.file_manifest(model)
    ref = ROOT / "results/v3c_reproduction/runs/v3c_repro_R_ce_instrdialog_seed42/run_metadata.json"
    if model_hashes != json.loads(ref.read_text())["model_and_tokenizer_files"]:
        raise ValueError("Model files differ from v3")
    model_id = hashlib.sha256(json.dumps(model_hashes, sort_keys=True).encode()).hexdigest()
    datasets = json.loads((data / "manifest.json").read_text())["streams"]
    for stream in STREAMS:
        spec = datasets[stream]
        if engine.sha256(data / spec["path"]) != spec["sha256"]:
            raise ValueError(f"Dataset hash changed: {stream}")
        if len(spec["tasks"]) != engine.expected_tasks(stream):
            raise ValueError("Wrong task count")
    entries = []
    for names in (tuple(PHASE0)[:2], tuple(PHASE0)[2:], ADAPTATIONS + CONTROLS):
        for seed in SEEDS:
            for name in names:
                for stream in STREAMS:
                    spec = datasets[stream]
                    cfg = config(name, stream, seed, Path(spec["path"]).name)
                    proto = cfg["v31"]
                    path = directory / (proto["run_id"] + ".yaml")
                    raw = yaml.safe_dump(cfg, sort_keys=False)
                    if path.exists() and path.read_text() != raw:
                        raise RuntimeError("Cannot overwrite a different registered configuration")
                    path.write_text(raw)
                    entries.append(dict(**proto, config=str(path), config_sha256=engine.sha256(path),
                                        data_sha256=spec["sha256"], model_sha256=model_id, git_sha=revision,
                                        counts=[r["eval_count"] for r in spec["tasks"]]))
    path = root / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != entries:
        if (root / "status.json").exists():
            raise RuntimeError("Isolate prior attempts from a different registration")
    engine.atomic_json(path, entries)
    return path


def wait_for_device(root):
    while True:
        gpu = ["nvidia-smi", "--id=0", "--format=csv,noheader,nounits"]
        free = int(subprocess.check_output(gpu + ["--query-gpu=memory.free"], text=True).strip())
        busy = subprocess.check_output(gpu + ["--query-compute-apps=pid"], text=True).strip()
        if not busy and free >= 22528 and not (root / "PAUSE").exists():
            if shutil.disk_usage(root).free < 5 * (1024**3):
                raise RuntimeError("Insufficient disk headroom for another run")
            return
        time.sleep(30)


def validate_v4(entry, attempt):
    run = attempt / "runs" / entry["run_id"]
    final = json.loads((run / "final_metrics.json").read_text())["final"]
    for field in FIELDS:
        if not math.isfinite(final[f"eval.{field}"]):
            raise ValueError(f"Non-finite {field}")
    if final["eval.forgetting"] is not None:
        raise ValueError("Sparse trajectory reported peak forgetting")
    for sid, count in enumerate(entry["counts"]):
        folder = run / f"segment_{sid:03d}"
        values = json.loads((folder / "eval_metrics.json").read_text())
        train = json.loads((folder / "train_metrics.json").read_text())
        if train.get("batches", 0) <= 0 or any(train.get(k) for k in
                ("holdout_in_train", "holdout_in_memory", "eval_split_read_for_selection")):
            raise ValueError(f"Training audit failed at {sid}")
        audit = train.get("holdout_audit", {})
        total = train.get("presentations", audit.get("n_train_examples"))
        if total != (56 if sid else 45):
            raise ValueError(f"Presentation mismatch at {sid}: {total}")
        if train["batches"] != math.ceil(total / 2) or train.get("skipped_unsupervised", 0):
            raise ValueError(f"Incorrect number of updates or missing supervision at {sid}")
        if entry.get("method_id") in PHASE0:
            if train.get("n_replay") != (11 if sid else 0) or train.get("supervised_examples") != total:
                raise ValueError(f"Replay/CE budget mismatch at {sid}")
            eligible = train["replay_log"]["opsd_eligible"]
            if len(eligible) != total or train["rollout_sampled_examples"] > sum(eligible):
                raise ValueError(f"Invalid scope gate at {sid}")
            if train["opsd_effective_examples"] > train["rollout_sampled_examples"]:
                raise ValueError(f"Invalid rollout gate at {sid}")
        last = sid == len(entry["counts"])-1
        expected = dict(enumerate(entry["counts"])) if last else {sid: count}
        actual = {int(k): v["n"] for k,v in values["extra"]["task_counts"].items()}
        if expected != actual:
            raise ValueError(f"Evaluation coverage mismatch at {sid}")
    return run


def compare(results):
    report = {}
    for name in ("sddr_replay", "sddr_current_replay", "sddr_ce"):
        opponents = ("r_ce", "u_ce") if name == "sddr_ce" else ("u_ce","sddr_ce","sddr_vanilla")
        pairs = {}
        for stream in STREAMS:
            for other in opponents:
                key = stream + "_vs_" + other
                try:
                    delta = [results[name, stream, seed] - results[other, stream, seed] for seed in SEEDS]
                except KeyError:
                    continue
                pairs[key] = dict(mean_delta=stats.mean(delta), paired_delta=delta, wins=sum(x>0 for x in delta))
        required = [stream+"_vs_"+other for stream in STREAMS for other in opponents[:2]]
        passed = all(pairs[k]["mean_delta"] > 0 for k in required) if all(k in pairs for k in required) else None
        report[name] = dict(beats_both_on_both_streams=passed, paired=pairs)
    return report


def export_summary(root, manifest, statuses):
    rows, accuracy = {}, {}
    for entry in manifest:
        status = statuses[entry["run_id"]]
        if status["status"] != "completed":
            continue
        folder = Path(status["result_dir"])
        final = json.loads((folder / "final_metrics.json").read_text())["final"]
        method, stream, seed = entry["method_id"], entry["stream"], entry["seed"]
        values = {k: final["eval."+k] for k in FIELDS}
        accuracy[method,stream,seed] = values["seen_avg_score"]
        evidence = [json.loads(p.read_text()) for p in folder.glob("segment_*/eval_metrics.json")]
        training = [json.loads(p.read_text()) for p in folder.glob("segment_*/train_metrics.json")]
        values["total_training_seconds"] = sum(r["training_seconds"] for r in training)
        values["total_eval_seconds"] = sum(r["evaluation_seconds"] for r in evidence)
        values["max_eval_seconds"] = max(r["evaluation_seconds"] for r in evidence)
        for key in ("batches", "rollout_sampled_examples", "opsd_effective_examples",
                    "opsd_skipped_scope", "opsd_skipped_quality", "opsd_skipped_long"):
            if all(key in r for r in training):
                values[key] = sum(r[key] for r in training)
        values["peak_gpu_bytes"] = max(r["peak_gpu_bytes"] for r in evidence)
        rows.setdefault(method+"/"+stream, {})[str(seed)] = values
    means = {}
    for label, runs in rows.items():
        if len(runs) == len(SEEDS):
            means[label] = {field: dict(mean=stats.mean(r[field] for r in runs.values()),
                                        sd=stats.stdev(r[field] for r in runs.values()))
                            for field in next(iter(runs.values()))}
    engine.atomic_json(root / "summary.json", dict(seeds=SEEDS, measurements=rows, complete=means,
                                                   supplementary=SUPPLEMENTARY, comparisons=compare(accuracy)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register-only", action="store_true")
    parser.add_argument("--stage", choices=("1","2","all"), default="all")
    parser.add_argument("--run-id")
    args = parser.parse_args()
    root, data, model = (Path(os.environ[k]).resolve() for k in ("OPD_RUN_ROOT","OPD_DATA_ROOT","OPD_MODEL_ROOT"))
    for child in ("runs","checkpoints","logs","caches"):
        (root / child).mkdir(parents=True, exist_ok=True)
    with (root/"queue.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        if engine.git_dirty(ROOT):
            raise RuntimeError("Uncommitted code changes")
        args.manifest = register(root, data, model)
        args.resume = True
        entries = json.loads(args.manifest.read_text())
        print(f"Registered {len(entries)} runs at {args.manifest}", flush=True)
        if args.register_only:
            return
        signal.signal(signal.SIGUSR1, engine.request_stop)
        engine.execute(root, data, model, args)
        statuses = json.loads((root / "status.json").read_text())
        export_summary(root, entries, statuses)
        if any(r["status"] != "completed" for key, r in statuses.items()
               if (not args.run_id or args.run_id == key) and args.stage in ("all", str(r["stage"]))):
            raise SystemExit("Not all requested runs completed. See status.json.")


if __name__ == "__main__":
    main()
