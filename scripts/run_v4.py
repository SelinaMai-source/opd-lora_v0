"""Register, validate, run and aggregate the v4 Fixed56 queue (one GPU at a time)."""
from __future__ import annotations

import argparse
import fcntl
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
from scripts.v4_plan import (SEEDS, STREAMS, GROUPS, ORDER_SEED, GATE_PROFILES, model_files,
                             planned_runs, stage2_plan, combined_report)
from scripts.v4_review import (SCOPES, digest, write_review, approve, pilot_review,
                               enforce_pilot, gate_counts, mechanisms)

ROOT = Path(__file__).resolve().parents[1]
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


def config(name, stream, seed, filename, *, profile="strict", group=None):
    cfg = yaml.safe_load(TEMPLATE.read_text())
    policy, weight, scope, temp = options(name)
    rid = f"v4_{name}_{stream}_seed{seed}"
    external = name not in PHASE0 and name not in {"r_opsd", "u_opsd"}
    cfg.update(seed=seed, experiment_name=name, baseline_name=name if external else "ce_opsd_replay")
    cfg["model"]["device"] = "cuda"
    if group == "qwen":
        cfg["model"].update(backbone_name="qwen2.5-7b-instruct", hf_model_name_or_path="${OPD_QWEN_ROOT}",
                            completion_only_response_template="<|im_start|>assistant\n")
    if group:
        rid = f"v4_{group}_{name}_{stream}_seed{seed}"
    cfg["paths"].update(processed_stream_file=filename, processed_stream_dir="${OPD_DATA_ROOT}/"+stream)
    cfg["output"].update(run_name=rid, save_final_adapter=False)
    cfg["opsd"].update(gate_scope=scope, rollout_temperature=temp, max_length_ratio=4.)
    overlap, short = GATE_PROFILES[profile] if name in SCOPES else GATE_PROFILES["strict"]
    cfg["opsd"].update(require_positive_f1=overlap, short_answer_max_words=short,
                       log_diagnostics=group == "diagnostics")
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
    cfg["v31"].update(backbone="qwen" if group == "qwen" else "llama",
                      order_seed=ORDER_SEED if group == "shuffled" else None,
                      gate_profile=profile, diagnostics=group == "diagnostics")
    if group:
        cfg["v31"].update(stage=2, experiment_group=group)
    if name == "inscl":
        cfg["v31"]["tagging_protocol"] = "inscl_intent_json_v1"
    return cfg


def first_stage():
    return [dict(method_id=name, stream=stream, seed=seed)
            for names in (SCOPES, tuple(n for n in PHASE0 if n not in SCOPES))
            for seed in SEEDS for name in names for stream in STREAMS]


def freeze(path, payload):
    if path.exists():
        if json.loads(path.read_text()) != payload:
            raise RuntimeError(f"Registration differs at {path}. Use a separate run root.")
    else:
        engine.atomic_json(path, payload)


def register(root, data, model, *, profile="strict", group=None, winner=None):
    backbone = "qwen" if group == "qwen" else "llama"
    model_hashes = model_files(backbone)
    if engine.file_manifest(model, include_merges=backbone == "qwen") != model_hashes:
        raise ValueError(f"{backbone} files differ from the locked model")
    if group and winner not in SCOPES:
        raise ValueError("Stage 2 needs a reviewed scope")
    datasets = validated_streams(data)
    rows = planned_runs(group, winner) if group else first_stage()
    configs = (config(row["method_id"], row["stream"], row["seed"],
                      Path(datasets[row["stream"]]["path"]).name, profile=profile, group=group)
               for row in rows)
    path = register_configs(root, datasets, model_hashes, configs)
    if not group:
        freeze(root / "stage2_plan.json", stage2_plan(json.loads(path.read_text())))
    return path


def validated_streams(data):
    datasets = json.loads((data / "manifest.json").read_text())["streams"]
    for stream in STREAMS:
        spec = datasets[stream]
        if engine.sha256(data / spec["path"]) != spec["sha256"]:
            raise ValueError(f"Dataset hash changed: {stream}")
        if len(spec["tasks"]) != engine.expected_tasks(stream):
            raise ValueError("Wrong task count")
    return datasets


def register_configs(root, datasets, model_hashes, configs, *, source=ROOT):
    directory = root / "registered"
    directory.mkdir(parents=True, exist_ok=True)
    revision = engine.git_head(source)
    entries = []
    for cfg in configs:
        spec = datasets[cfg["v31"]["stream"]]
        proto = cfg["v31"]
        path = directory / (proto["run_id"] + ".yaml")
        raw = yaml.safe_dump(cfg, sort_keys=False)
        if path.exists() and path.read_text() != raw:
            raise RuntimeError("Cannot overwrite a different registered configuration")
        if not path.exists():
            path.write_text(raw)
        entries.append(dict(**proto, config=str(path), config_sha256=engine.sha256(path),
                            data_sha256=spec["sha256"], model_sha256=digest(model_hashes), git_sha=revision,
                            counts=[r["eval_count"] for r in spec["tasks"]]))
    path = root / "manifest.json"
    freeze(path, entries)
    return path


def wait_for_device(root):
    while True:
        gpu = ["nvidia-smi", "--id=0", "--format=csv,noheader,nounits"]
        free = int(subprocess.check_output(gpu + ["--query-gpu=memory.free"], text=True).strip())
        busy = subprocess.check_output(gpu + ["--query-compute-apps=pid"], text=True).strip()
        parent = Path(os.environ.get("OPD_RUN_ROOT", root))
        if not busy and free >= 22528 and not any((p / "PAUSE").exists() for p in (root, parent)):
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
        if entry.get("acl_main"):
            sampled = train.get("rollout_sampled_examples")
            if not isinstance(sampled, int) or sampled < 0:
                raise ValueError(f"Missing or invalid rollout count at {sid}")
            if not train["optimizer"] or any(group["lr"] != 2e-4 for group in train["optimizer"]):
                raise ValueError(f"Learning rate drift at {sid}")
            if entry["method_id"] == "sdft" and sampled != total:
                raise ValueError(f"Missing SDFT rollout attempts at {sid}")
            if not entry["external"] and train.get("lambda_opsd") != entry["lambda_opsd"]:
                raise ValueError(f"Unexpected distillation weight at {sid}")
        if entry.get("method_id") in PHASE0 or (entry.get("acl_main") and entry["method_id"] == "r_opsd"):
            if train.get("n_replay") != (11 if sid else 0) or train.get("supervised_examples") != total:
                raise ValueError(f"Replay/CE budget mismatch at {sid}")
            eligible = train["replay_log"]["opsd_eligible"]
            if len(eligible) != total or train["rollout_sampled_examples"] > sum(eligible):
                raise ValueError(f"Invalid scope gate at {sid}")
            if train["opsd_effective_examples"] > train["rollout_sampled_examples"]:
                raise ValueError(f"Invalid rollout gate at {sid}")
        if entry.get("diagnostics"):
            mechanisms([train])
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


def build_summary(manifest, statuses):
    rows, accuracy, gates, diagnostics = {}, {}, {}, {}
    seeds = list(dict.fromkeys(e["seed"] for e in manifest))
    phase1 = all(e["stage"] == 1 for e in manifest)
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
        training = [json.loads(p.read_text()) for p in sorted(folder.glob("segment_*/train_metrics.json"))]
        key = f"{method}/{stream}/{seed}"
        if method in SCOPES:
            gates[key] = gate_counts(training)
        if entry.get("diagnostics"):
            diagnostics[key] = mechanisms(training)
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
        if set(runs) == set(map(str, seeds)):
            means[label] = {field: dict(mean=stats.mean(r[field] for r in runs.values()),
                                        sd=stats.stdev(r[field] for r in runs.values()) if len(seeds) > 1 else None)
                            for field in sorted(set.intersection(*(set(r) for r in runs.values())))}
    summary = dict(seeds=seeds, measurements=rows, complete=means, gates=gates,
                   completed=sum(len(r) for r in rows.values()), mechanisms=diagnostics,
                   registration=digest(manifest), comparisons=compare(accuracy) if phase1 else {})
    return summary


def export_summary(root, manifest, statuses):
    summary = build_summary(manifest, statuses)
    engine.atomic_json(root / "summary.json", summary)
    if len(manifest) == 36 and all(e["stage"] == 1 for e in manifest):
        pilot_review(root, manifest, statuses)
        write_review(root, summary)
    return summary


def run_group(root, data, model, args, group=None):
    for child in ("runs", "checkpoints", "logs", "caches"):
        (root / child).mkdir(parents=True, exist_ok=True)
    args.manifest = register(root, data, model, profile=args.gate_profile, group=group, winner=args.winner)
    entries = json.loads(args.manifest.read_text())
    print(f"Registered {len(entries)} runs at {args.manifest}", flush=True)
    if args.register_only:
        return

    def guard(entry, manifest, statuses):
        if not group and entry not in manifest[:2]:
            enforce_pilot(root, manifest, statuses, args.accept_pilot)

    engine.execute(root, data, model, args, before_run=guard)
    statuses = json.loads((root / "status.json").read_text())
    result = export_summary(root, entries, statuses)
    if any(statuses[e["run_id"]]["status"] != "completed" for e in entries
           if not args.run_id or args.run_id == e["run_id"]):
        raise RuntimeError(f"Unfinished runs. See {root / 'status.json'}")
    return result


def reviewed_stage(root, data, model, args):
    """Recompute the report from validated evidence before accepting a human decision."""
    first = register(root, data, model, profile=args.gate_profile)
    entries = json.loads(first.read_text())
    statuses = json.loads((root / "status.json").read_text())
    for e in entries:
        state = statuses[e["run_id"]]
        if state["status"] != "completed":
            raise ValueError("Stage 1 incomplete")
        run = validate_v4(e, Path(state["attempts"][-1]["attempt_dir"]))
        if str(run) != state["result_dir"]:
            raise ValueError("Result directory mismatch")
    summary = export_summary(root, entries, statuses)
    approve(summary, args.winner, args.approve_summary)
    dest = root / "stage2"
    dest.mkdir(exist_ok=True)
    freeze(dest / "decision.json", dict(winner=args.winner, summary_digest=digest(summary),
                                        plan=digest(stage2_plan(entries))))
    for group in GROUPS:
        if engine.STOP_AFTER_RUN:
            break
        group_model, group_data = model, data
        if group == "qwen":
            group_model = Path(os.environ.get("OPD_QWEN_ROOT", model.parent / "Qwen2.5-7B-Instruct"))
        if group == "shuffled":
            from scripts.v4_order import prepare_order
            group_data = root / "shuffled_data"
            prepare_order(data, group_data, ORDER_SEED)
        run_group(dest / group, group_data, group_model, args, group)
        if not args.register_only:
            combined_report(root, summary, args.winner)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register-only", action="store_true")
    parser.add_argument("--stage", choices=("1","2"), default="1")
    parser.add_argument("--gate-profile", choices=tuple(GATE_PROFILES), default="strict")
    parser.add_argument("--run-id", help="Replay one registered Stage 1 run")
    parser.add_argument("--accept-pilot", help="Explicitly acknowledge a reviewed low-survival pilot digest")
    parser.add_argument("--winner", choices=SCOPES)
    parser.add_argument("--approve-summary", help="Human-reviewed digest from stage1_review.json")
    args = parser.parse_args(argv)
    if args.stage == "2":
        if not args.winner or not args.approve_summary or args.run_id or args.accept_pilot:
            parser.error("Stage 2 needs --winner and --approve-summary after the complete screen")
    elif args.winner or args.approve_summary:
        parser.error("Stage 1 cannot approve Stage 2")
    args.resume = True
    return args


def main():
    args = parse_args()
    root, data, model = (Path(os.environ[k]).resolve() for k in ("OPD_RUN_ROOT","OPD_DATA_ROOT","OPD_MODEL_ROOT"))
    root.mkdir(parents=True, exist_ok=True)
    with (root/"queue.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if engine.git_dirty(ROOT):
            raise RuntimeError("Uncommitted code changes")
        signal.signal(signal.SIGUSR1, engine.request_stop)
        if args.stage == "1":
            run_group(root, data, model, args)
            if not args.register_only:
                print("Stage 1 stopped for manual review. Inspect stage1_review.json and summary.json.")
        else:
            reviewed_stage(root, data, model, args)


if __name__ == "__main__":
    main()
