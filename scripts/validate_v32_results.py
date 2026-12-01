"""Validate diagnostics, run identities, and matched budgets for v3.2."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from scripts.export_v31_results import numeric_run
from scripts.v31_matrix import ROOT, FIXED_PROTOCOL
from scripts.v32_matrix import DEST
from scripts.v3c_repro_instrument import atomic_json


def validate_diagnostics(run_root):
    diagnostics = run_root / "diagnostics"
    statuses = json.loads((diagnostics / "status.json").read_text())
    if len(statuses) != 24 or any(s["status"] != "completed" for s in statuses.values()):
        raise ValueError("The registered first-stage diagnostics require 24 successful runs")
    groups = defaultdict(list)
    for name, status in statuses.items():
        work = Path(status["path"])
        trace = json.loads((work / "trace.json").read_text())
        result = work / "runs" / name / "segment_000"
        train = json.loads((result / "train_metrics.json").read_text())
        evaluation = json.loads((result / "eval_metrics.json").read_text())
        objective = "opsd" if "_opsd_" in name else "ce"
        stream = "instrdialogpp" if "_instrdialogpp_" in name else "instrdialog"
        checks = {
            "fit_only": train["holdout_n"] == 5 and len(trace["training_order"]) == 45,
            "zero_replay": train["n_replay"] == 0,
            "finite_update": trace["first_update"]["lora_params_changed"]
            and bool(trace["first_gradient"]) and all(g["finite"] for g in trace["first_gradient"].values()),
            "opsd_matches_objective": bool(trace["opsd"]) == (objective == "opsd"),
        }
        if objective == "opsd":
            checks.update(frozen_teacher=all(not row["requires_grad"] for row in trace["teacher_forwards"]),
                          positive_distillation=any(row.get("rollout_token_total", 0) > 0
                                                   and row.get("loss", 0) > 0 for row in trace["opsd"]))
        if not all(checks.values()):
            raise ValueError(f"{name} diagnostic failed: {checks}")
        groups[(stream, objective)].append({
            "run_id": name, **{k: trace[k] for k in ("initial_adapter", "initial_rng", "rng_before_selection",
                        "rng_after_selection", "training_order", "updated_adapter", "final_adapter")},
            "stage_token_f1": evaluation["token_f1_mean"], "gpu_wall_seconds": status["gpu_wall_seconds"],
            "rollout_tokens": sum(len(tokens) for batch in trace["rollouts"] for tokens in batch),
            "first_update_grad_norm": trace["first_update"]["grad_norm"], "checks": checks,
        })
    output = []
    for (stream, objective), rows in groups.items():
        shared = ("initial_adapter", "initial_rng", "rng_before_selection", "rng_after_selection", "training_order")
        consistency = {key: all(r[key] == rows[0][key] for r in rows) for key in shared}
        if not all(consistency.values()):
            raise ValueError(f"The first-stage training or RNG differs before updates: {stream} {objective} {consistency}")
        output.append({"stream": stream, "objective": objective, "consistency": consistency, "runs": rows})
    atomic_json(diagnostics / "validation.json", output)
    return output


def prior_index(previous):
    return json.loads((previous / "status.json").read_text())


def validate_run(entry, state, prior):
    run = Path(state["result_dir"])
    numeric = numeric_run(run, entry["stream"])
    final = json.loads((run / "final_metrics.json").read_text())
    if final["run_id"] != entry["run_id"]:
        raise ValueError("Run identity mismatch")
    logs = [json.loads(line) for line in (run / "replay_log.jsonl").read_text().splitlines()]
    if len(logs) != len(numeric["stages"]):
        raise ValueError("Incomplete replay logs")
    old = prior[entry["paired_source_run_id"]]
    baseline = Path(old["result_dir"])
    anchor = [json.loads(line) for line in (baseline / "replay_log.jsonl").read_text().splitlines()]
    if len(logs) != len(anchor):
        raise ValueError("Run and registered anchor differ in task count")
    new_meta = state["attempts"][-1]
    old_meta = old["attempts"][-1]
    for k in ("data_sha256", "model_sha256"):
        if new_meta[k] != old_meta[k]:
            raise ValueError(f"Model or dataset mismatch: {k}")
    report = []
    for i, (new, old_stage) in enumerate(zip(logs, anchor)):
        keys = ["n_current", "n_replay_actual", "presentations", "train_steps"]
        if entry["training_protocol_id"] == FIXED_PROTOCOL:
            keys.extend(("current_plan_sha256", "current_permutation_sha256", "memory_plan_sha256"))
        if any(new[k] != old_stage[k] for k in keys):
            raise ValueError(f"Budget or shared-plan discrepancy at stage {i}")
        if not (run / "eval_debug" / f"eval_segment_{i:03d}.json.gz").is_file():
            raise ValueError(f"Missing compressed predictions at stage {i}")
        if numeric["stages"][i]["metric_libraries"] != {"rouge_score": False, "sacrebleu": False}:
            raise ValueError(f"Evaluation backend mismatch at stage {i}")
        train = json.loads((run / f"segment_{i:03d}" / "train_metrics.json").read_text())
        if train["holdout_in_memory"] or train["holdout_in_train"] or train["eval_split_read_for_selection"]:
            raise ValueError(f"Evaluation or monitor leakage at stage {i}")
        report.append({"stage": i, "presentations": new["presentations"], "replay": new["n_replay_actual"],
                       "current": new["n_current"], "steps": new["train_steps"]})
    numeric["budget_validation"] = report
    return numeric


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--diagnostics", action="store_true")
    args = parser.parse_args()
    if args.diagnostics:
        print(f"Validated {sum(len(x['runs']) for x in validate_diagnostics(args.run_root))} first-stage runs")
        return
    statuses = json.loads((args.run_root / "status.json").read_text())
    prior = prior_index(args.previous)
    for entry in json.loads((DEST / "manifest.json").read_text()):
        status = statuses.get(entry["run_id"], {})
        if status.get("status") == "completed":
            validate_run(entry, status, prior)
            print(entry["run_id"], "validated")


if __name__ == "__main__":
    main()
