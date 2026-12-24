"""Fixed56 configuration and full-run audit, shared by the CPU fixture and CLI."""
from __future__ import annotations

import json
import math
from pathlib import Path
import statistics as stats

import yaml

from scripts import artifacts as engine
from scripts.v4_plan import SEEDS, STREAMS, ORDER_SEED, GATE_PROFILES
from scripts.v4_review import SCOPES, digest, write_review, pilot_review, gate_counts, mechanisms

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "configs/template.yaml"

PHASE0 = {
    "sddr_replay": ("fixed_sddr", .2, "compat_replay", .5),
    "sddr_current_replay": ("fixed_sddr", .2, "current_compat_replay", .5),
    "sddr_ce": ("fixed_sddr", 0., "all", 1.),
    "u_ce": ("fixed_compat_uniform", 0., "all", 1.),
    "r_ce": ("fixed_random", 0., "all", 1.),
    "sddr_vanilla": ("fixed_sddr", .2, "all", 1.),
}
ADAPTATIONS = ("clora", "forever", "kpig", "sdft", "slora", "sers")
CONTROLS = ("r_opsd", "sft")
SUPPLEMENTARY = {}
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
