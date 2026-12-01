"""Build v3.2 public numeric evidence and protocol-matched comparison tables."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean, stdev

from scripts.backfill_history import write_csv
from scripts.export_v31_results import METRICS, METRIC_LABELS, fmt, summarize, summary_table, table
from scripts.export_v3c_reproduction import write_matrix
from scripts.v31_matrix import ROOT, MAIN_SEEDS, EXTRA_SEEDS, FIXED_PROTOCOL, CURRENT_PROTOCOL, EVAL_PROTOCOL
from scripts.v32_matrix import DEST, FIXED_U, MATCHED_P, MATCHED_R
from scripts.validate_v32_results import prior_index, validate_run
from scripts.v3c_repro_instrument import atomic_bytes, atomic_json


RHO20 = ("random_rho20_fixed56_ce_opsd", FIXED_U, "pgdr_rho20_fixed56_ce_opsd")
REPLACEMENT = (MATCHED_P, "replay_perturbation_replace25_ce_opsd", "replay_perturbation_replace50_ce_opsd")
COMPONENT = (MATCHED_R, "dual_replay_related_only_ce_opsd", "dual_replay_degraded_only_ce_opsd", MATCHED_P)
FACTORIAL = tuple(f"v3c_{m}_{obj}" for m in "RUP" for obj in ("ce", "opsd"))
RATE = ("no_replay_rho00_fixed56_ce_opsd", *(f"{m}_rho{rho}_fixed56_ce_opsd"
           for m in ("random","pgdr") for rho in (10,20,40)), FIXED_U)


def json_rows(path):
    return json.loads(path.read_text()) if path.is_file() else []


def save_table(directory, name, rows, markdown=None):
    directory.mkdir(parents=True, exist_ok=True)
    atomic_json(directory / f"{name}.json", rows)
    if rows:
        write_csv(directory / f"{name}.csv", rows)
    if markdown is not None:
        atomic_bytes(directory / f"{name}.md", ("# " + name.replace("_", " ").title() + "\n\n" + markdown + "\n").encode())


def read_public_runs(root, previous, destination):
    state_file = root / "status.json"
    statuses = json.loads(state_file.read_text()) if state_file.is_file() else {}
    prior = prior_index(previous)
    rows = []
    for entry in json_rows(DEST / "manifest.json"):
        run_id = entry["run_id"]
        state = statuses.get(run_id, {})
        row = dict(entry, training_status=state.get("status", "planned"), metrics_status="missing",
                   **dict.fromkeys(METRICS))
        if state.get("status") == "completed":
            try:
                numeric = validate_run(entry, state, prior)
            except (ValueError, KeyError, OSError) as error:
                row.update(training_status="invalidated", validation_error=str(error))
            else:
                row.update(numeric["final"], metrics_status="complete", training_status="validated")
                path = destination / "runs" / run_id
                execution = state["attempts"][-1]
                numeric["provenance"] = {k: execution.get(k) for k in (
                    "git_sha", "data_sha256", "model_sha256", "effective_config_sha256", "start_time",
                    "end_time", "gradient_checkpointing", "packages",
                )}
                numeric["provenance"]["registered_config"] = entry["config"]
                atomic_json(path / "numeric.json", numeric)
                write_matrix(path / "strict_accuracy_matrix.csv", numeric["strict_matrix"])
                write_matrix(path / "task_aware_accuracy_matrix.csv", numeric["task_aware_matrix"])
        rows.append(row)
    return rows


def paired(rows):
    index = {}
    for row in rows:
        key = (row["training_protocol_id"], row["evaluation_protocol_id"], row["stream"], row["method_id"], row["seed"])
        if key in index:
            raise ValueError(f"Duplicate experimental identity {key}")
        index[key] = row
    comparisons = [
        ("fixed56_P_minus_R", FIXED_PROTOCOL, {RHO20[2]:1, RHO20[0]:-1}),
        ("fixed56_U_minus_R", FIXED_PROTOCOL, {RHO20[1]:1, RHO20[0]:-1}),
        ("fixed56_P_minus_U", FIXED_PROTOCOL, {RHO20[2]:1, RHO20[1]:-1}),
        ("component_full_minus_related", CURRENT_PROTOCOL, {COMPONENT[3]:1, COMPONENT[1]:-1}),
        ("component_full_minus_degraded", CURRENT_PROTOCOL, {COMPONENT[3]:1, COMPONENT[2]:-1}),
        ("component_full_minus_random", CURRENT_PROTOCOL, {COMPONENT[3]:1, COMPONENT[0]:-1}),
        ("component_related_minus_random", CURRENT_PROTOCOL, {COMPONENT[1]:1, COMPONENT[0]:-1}),
        ("component_degraded_minus_random", CURRENT_PROTOCOL, {COMPONENT[2]:1, COMPONENT[0]:-1}),
        ("replacement25_minus_0", CURRENT_PROTOCOL, {REPLACEMENT[1]:1, REPLACEMENT[0]:-1}),
        ("replacement50_minus_0", CURRENT_PROTOCOL, {REPLACEMENT[2]:1, REPLACEMENT[0]:-1}),
        ("v3c_factorial_interaction", "v3c_reference_commit_reproduction",
         {"v3c_P_opsd":1,"v3c_P_ce":-1,"v3c_R_opsd":-1,"v3c_R_ce":1}),
    ]
    raw, summaries = [], []
    for name, training, terms in comparisons:
        evaluation = (EVAL_PROTOCOL+"_reference") if name.startswith("v3c_") else EVAL_PROTOCOL
        extra = EXTRA_SEEDS if name.startswith("fixed56") else ()
        for stream in ("instrdialog","instrdialogpp"):
            records = {}
            for seed in MAIN_SEEDS + extra:
                match = [index.get((training,evaluation,stream,method,seed)) for method in terms]
                valid = all(r and r["metrics_status"]=="complete" for r in match)
                record = {"contrast":name,"stream":stream,"seed":seed,"status":"complete" if valid else "incomplete",
                          "training_protocol_id":training,"evaluation_protocol_id":evaluation,"run_ids":
                          [r["run_id"] for r in match if r]}
                record.update({m:sum(weight*r[m] for weight,r in zip(terms.values(),match)) if valid else None
                               for m in METRICS})
                raw.append(record)
                records[seed]=record
            for cohort in ((MAIN_SEEDS, MAIN_SEEDS + extra) if extra else (MAIN_SEEDS,)):
                chosen = [records[s] for s in cohort if records[s]["status"]=="complete"]
                complete = len(chosen)==len(cohort)
                summary = {"contrast":name,"stream":stream,"n":len(chosen),"expected_n":len(cohort),
                           "status":"complete" if complete else "incomplete",
                           "training_protocol_id":training,"evaluation_protocol_id":evaluation}
                for metric in METRICS:
                    scores = [r[metric] for r in chosen] if complete else []
                    better = [-v for v in scores] if "forgetting" in metric else scores
                    center, spread = (mean(scores), stdev(scores)) if scores else (None, None)
                    half_width = {3:4.302653, 5:2.776445}[len(cohort)] * spread / len(cohort)**.5 if scores else None
                    summary.update({metric+"_mean":center, metric+"_sd":spread,
                                    metric+"_descriptive_t95_low":center-half_width if scores else None,
                                    metric+"_descriptive_t95_high":center+half_width if scores else None,
                                    metric+"_wins":sum(v>1e-12 for v in better) if scores else None,
                                    metric+"_ties":sum(abs(v)<=1e-12 for v in better) if scores else None,
                                    metric+"_losses":sum(v< -1e-12 for v in better) if scores else None})
                summaries.append(summary)
    return raw, summaries


def mechanism_rows(rows, root, previous):
    scopes = {**prior_index(previous), **json.loads((root/"status.json").read_text())} if (root/"status.json").is_file() else prior_index(previous)
    output = []
    for row in rows:
        if row["method_id"] not in RHO20 + COMPONENT + REPLACEMENT or row["metrics_status"]!="complete":
            continue
        meta = scopes.get(row["run_id"])
        if not meta or not meta.get("result_dir"):
            continue
        path = Path(meta["result_dir"])
        total = Counter()
        logs = [json.loads(l) for l in (path/"replay_log.jsonl").read_text().splitlines()]
        for i, log in enumerate(logs):
            selected = {int(x["segment_id"]):int(x["n_replay"]) for x in log["per_segment"]}
            total.update(selected)
            fraction = log.get("replacement_fraction")
            output.append({key:row[key] for key in ("run_id","method_id","stream","seed","training_protocol_id",
                                                  "evaluation_protocol_id")} | {
                "stage":i,"candidate_task_ids":log.get("candidate_task_ids"),
                "compatible_task_ids":log.get("compatible_task_ids"),"candidate_cosines":log.get("candidate_cosine_scores"),
                "ranked_task_ids":log.get("ranked_segment_ids"),"selected_cosines":log.get("selected_cosine_scores"),
                "distinct_tasks":len(selected),"concentration":max(selected.values(),default=0)/max(1,sum(selected.values())),
                "cumulative_replay_by_task":dict(total),"related_sources":log.get("related_source_segment_ids"),
                "degraded_sources":log.get("degraded_source_segment_ids"),"selected_hashes":log.get("replay_example_sha256"),
                "actual_replay":log["n_replay_actual"],"presentations":log["presentations"],
                "replacement_fraction":fraction,"replacement_actual":log.get("replacement_actual"),
                "budget_fraction":log.get("realized_replay_fraction"),"optimizer_steps":log["train_steps"],
            })
    return output


def export(run_root, previous, output):
    output.mkdir(parents=True, exist_ok=True)
    new = read_public_runs(run_root, previous, output)
    old = json_rows(ROOT / "results/v3_1/aggregate/per_seed.json")
    inscl = json_rows(ROOT / "results/inscl_intent_json/per_seed.json")
    rows = old + new + inscl
    by_three = summarize(rows, MAIN_SEEDS)
    by_five = summarize([r for r in rows if r["method_id"] in RHO20], MAIN_SEEDS + EXTRA_SEEDS)
    base = output / "aggregate"
    save_table(base,"per_seed",rows)
    save_table(base,"mean_std_3seed",by_three)
    save_table(base,"mean_std_5seed",by_five)
    pairs, estimates = paired(rows)
    save_table(base,"paired_effects",pairs)
    save_table(base,"paired_effects_summary",estimates)
    tables = output/"tables"
    selections = {
        "main_comparison_3seed":[r for r in by_three if r["method_id"] in RHO20],
        "fixed56_comparison_5seed":by_five,
        "factorial_ablation":[r for r in by_three if r["method_id"] in FACTORIAL],
        "dual_replay_ablation":[r for r in by_three if r["method_id"] in COMPONENT],
        "replay_rate_sensitivity":[r for r in by_three if r["method_id"] in RATE],
        "replay_perturbation":[r for r in by_three if r["method_id"] in REPLACEMENT],
        "baseline_validation":[r for r in by_three if "intent_json" in r["method_id"] or "sdft" in r["method_id"]],
    }
    for name, collection in selections.items():
        save_table(tables,name,collection,summary_table(collection))
    per_seed = table(new, ["Experiment","Data","Seed",*METRIC_LABELS,"Interpretation"], lambda r:[
        r["run_id"],r["stream"],r["seed"],*(fmt(r[k]) for k in METRICS),
        f"{r['training_protocol_id']}, {r['training_status']}",
    ])
    save_table(tables,"per_seed_results",new,per_seed)
    save_table(tables,"paired_effects",estimates,table(estimates,["Contrast","Stream","n","Accuracy Δ","BWT Δ","Status"],
               lambda r:[r["contrast"],r["stream"],r["n"],fmt(r["seen_avg_score_mean"]),fmt(r["bwt_mean"]),r["status"]]))
    mech=mechanism_rows(rows,run_root,previous)
    save_table(tables,"prototype_mechanism",mech,table(mech,["Method","Stream","Seed","Stage","Distinct tasks","Top share"],
               lambda r:[r["method_id"],r["stream"],r["seed"],r["stage"],r["distinct_tasks"],fmt(r["concentration"])]))
    costs=[]
    for row in new:
        nfile=output/"runs"/row["run_id"]/"numeric.json"
        if not nfile.is_file():
            continue
        record=json.loads(nfile.read_text())
        costs.append({"run_id":row["run_id"],"steps":sum(r["batches"] for r in record["training"]),
                      "training_seconds":sum(r["training_seconds"] for r in record["training"]),
                      "evaluation_seconds":sum(r["evaluation_seconds"] for r in record["stages"]),
                      "peak_gpu_bytes":max(r["peak_gpu_bytes"] for r in record["stages"])})
    save_table(tables,"computational_cost",costs,table(costs,["Run","Optimizer steps","Train seconds","Eval seconds","Peak GPU bytes"],
               lambda r:[r[k] for k in ("run_id","steps","training_seconds","evaluation_seconds","peak_gpu_bytes")]))
    coverage=dict(Counter(r["training_status"] for r in new))
    atomic_json(output/"coverage.json",coverage)
    save_table(tables,"experiment_coverage",new,table(new,["Run","Protocol","Status"],
               lambda r:[r["run_id"],r["training_protocol_id"],r["training_status"]]))
    write_csv(output/"manifest.csv",new)
    for folder in ("diagnostics","sdft_diagnostics"):
        for path in sorted((run_root/folder).glob("*.json")):
            if path.name in {"status.json","model_and_tokenizer.json"}:
                continue
            atomic_bytes(output/folder/path.name,path.read_bytes())
    return coverage


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("run-root","previous","output"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    args=parser.parse_args()
    print(export(args.run_root,args.previous,args.output))


if __name__=="__main__":
    main()
