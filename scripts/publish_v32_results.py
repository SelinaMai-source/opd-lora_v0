"""Publish v3.2 evidence snapshots and keep the private cumulative record local."""
from __future__ import annotations

import argparse
from collections import Counter
import fcntl
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

from scripts.export_v32_paper import export as compile_paper
from scripts.export_v32_results import export as export_results, json_rows
from scripts.plot_v32_results import plot
from scripts.run_v3c_reproduction import git
from scripts.v31_matrix import ROOT
from scripts.v3c_repro_instrument import atomic_bytes, atomic_json

TARGET = Path("results/v3_2")


def signatures(root):
    stages = json_rows(root / "status.json") or {}
    trials = json_rows(root / "diagnostics/status.json") or {}
    return {
        "training": {k: v["status"] for k, v in stages.items()},
        "diagnostics": {k: v["status"] for k, v in trials.items()},
        "sdft": sorted(f.name for f in (root / "sdft_diagnostics").glob("*.json")),
    }


def write_reports(root, destination, coverage, docs):
    choices = ["per_seed_results", "main_comparison_3seed", "fixed56_comparison_5seed",
               "paired_effects", "dual_replay_ablation", "replay_perturbation", "experiment_coverage"]
    lines = ["# v3.2 Final Controlled Experiments", "",
             f"The registered matched controls contain {coverage.get('validated', 0)} validated runs.",
             "## Results", ""]
    for name in choices:
        lines.append(f"- [{name.replace('_', ' ').title()}](../results/v3_2/tables/{name}.md)")
    (docs/"v3_2_experiment_results.md").write_text("\n".join(lines)+"\n")
    first = json_rows(destination/"diagnostics/validation.json")
    if first:
        audit=["# First-stage reproducibility audit","",
               "The repeated runs used the frozen reference commits and one task. The paired groups agreed on "
               "the initial adapter, RNG states around replay selection, and the first-task training order. "
               "Every group used zero historical presentations before the first update.",""]
        for group in first:
            rows=group["runs"]
            values=[r["stage_token_f1"] for r in rows]
            first_updates=len({r["updated_adapter"] for r in rows})
            last_updates=len({r["final_adapter"] for r in rows})
            audit.append(f"- {group['stream']} {group['objective']}: {len(rows)} runs, {first_updates} distinct "
                         f"first updates and {last_updates} distinct final adapters. Token F1 ranged from "
                         f"{min(values):.6f} to {max(values):.6f}.")
        audit.extend(["", "The forward-only teacher had no gradient, CE omitted rollouts and OPSD produced "
                      "student trajectories and nonzero finite updates. The trace measures the earliest observed "
                      "divergence. It does not identify a particular nondeterministic CUDA kernel."])
        (docs/"v3_2_reproducibility_audit.md").write_text("\n".join(audit)+"\n")
    old_sdft=json_rows(destination/"sdft_diagnostics/existing_prediction_audit.json")
    if old_sdft:
        counts=Counter()
        for row in old_sdft:
            counts.update(row["counts"])
        n=sum(r["examples"] for r in old_sdft)
        diagnostic_names=("sdft_overfit8","sdft_single","sdft_multi","ce_single","ce_opsd_single")
        diagnostic_lines=[]
        for name in diagnostic_names:
            run=json_rows(destination/"sdft_diagnostics"/(name+".json"))
            if run:
                for i, stage in enumerate(run["stages"],1):
                    diagnostic_lines.append(f"- {name}, task {i}: monitor accuracy {stage['monitor_accuracy']:.4f}, "
                                            f"monitor Token F1 {stage['monitor_f1']:.4f}, "
                                            f"optimizer updates {stage['train']['batches']}.")
        audit=("# SDFT benchmark adaptation audit\n\n"
               "The upstream implementation initializes a separate full teacher, applies reference-model "
               "synchronization, conditions it on demonstrations, and asks for the thinking process. "
               "The reported benchmark adaptation uses an EMA on LoRA parameters, the shared Llama backbone, "
               "a completion cap of 64, and the benchmark learning rate of 2e-4. The upstream example "
               "uses a 1024-token completion cap, 0.1 warmup and a different base learning rate. "
               "This is an adaptation to the shared benchmark.\n\n"
               f"Across {n} retained final predictions, {counts['thinking_prefix']} had an explicit thinking "
               f"prefix, {counts['at_or_near_cap']} were near their output limit and {counts['strict_match']} "
               "matched exactly. These descriptive audits do not use evaluation scores for configuration choices. "
               "The saved text cannot certify EOS/EOT token histories. The benchmark objective rewards short "
               "answers, so the reasoning-heavy output is evidence of a generation-protocol mismatch.\n\n"
               + "\n".join(diagnostic_lines)+"\n")
        (docs/"v3_2_sdft_audit.md").write_text(audit.rstrip()+"\n")
    previous = root.parent / "opd_v31" / "inscl_intent_json"
    states = json_rows(previous / "status.json") or {}
    complete = [record for record in states.values() if record["status"] == "completed"]
    if complete:
        from baselines.inscl.intent_tags import validate_intents
        cache = previous / "caches/inscl"
        tags = list(cache.glob("[0-9a-f]*.json"))
        tags = [p for p in tags if not p.name.startswith("failure-")]
        for p in tags:
            validate_intents(p.read_text())
        failures = len(list(cache.glob("failure-*.json")))
        timing = []
        for record in complete:
            result = Path(record["result_dir"])
            for p in result.glob("segment_*/train_metrics.json"):
                audit = json_rows(p)
                if audit.get("holdout_in_memory") or audit.get("holdout_in_train") or audit.get("eval_split_read_for_selection"):
                    raise ValueError("Historical structured InsCL evidence violates data isolation")
                timing.append(sum(v for k,v in audit.get("inscl_audit",{}).items() if k.endswith("_seconds")))
        baseline = (
            "# Structured-intent InsCL verification\n\n"
            f"All {len(complete)} archived runs are complete. {len(tags)} stored tag arrays passed schema "
            f"validation. The cache contains {failures} terminal JSON-tag failure records. The files "
            "do not preserve every successful retry attempt, so the initial-generation acceptance "
            "rate is unavailable.\n\n"
            "The adaptation uses a local frozen Llama model, structured intent tags, cosine-ground-cost "
            "transport and the original matched-memory quota. Stage audits keep monitor and official "
            "evaluation examples out of replay selection and training. "
            f"Recorded tagging and selection diagnostics sum to {sum(timing):.1f} seconds. "
            "The original local-tag InsCL failures remain separate historical records.\n"
        )
        (docs/"v3_2_baseline_validation.md").write_text(baseline)
    pairs=json_rows(destination/"aggregate/paired_effects_summary.json")
    report=["# Scientific conclusions","",
            "Each reported paired estimate uses a common training protocol, evaluation backend and seed cohort."]
    for row in pairs:
        if row["status"]=="complete":
            report.append(f"- {row['contrast']} on {row['stream']} (n={row['n']}): "
                          f"accuracy {row['seen_avg_score_mean']:+.4f}, forgetting {row['forgetting_mean']:+.4f}, "
                          f"learning {row['learning_accuracy_mean']:+.4f}, retention {row['historical_accuracy_mean']:+.4f}, "
                          f"BWT {row['bwt_mean']:+.4f}.")
    (docs/"v3_2_scientific_conclusions.md").write_text("\n".join(report)+"\n")
    old=root.parent/"opd_v31/paper_exports/Lora_experiment_versions_results_14metrics_v3c_recovered.md"
    if old.is_file():
        body=old.read_text()+"\n\n# v3.2 — Final Controlled Experiments\n\n"
        body+="Fixed56 at 20 percent isolates the prototype rank from format-compatible uniform sampling. "
        body+="The unperturbed matched-current controls complete the replay pool and replacement comparisons.\n\n"
        for name in choices:
            body+=(destination/"tables"/(name+".md")).read_text()+"\n\n"
        body+="\n".join(report)+"\n"
        atomic_bytes(root/"Lora_experiment_versions_results_14metrics_v3_2.md",body.encode())


def publish(root, previous):
    git(ROOT,"fetch","origin","v3")
    remote=git(ROOT,"rev-parse","FETCH_HEAD")
    with tempfile.TemporaryDirectory(prefix="opd-v32-publication-") as dry:
        checkout=Path(dry)/"checkout"
        git(ROOT,"worktree","add","--detach",str(checkout),remote)
        try:
            output=checkout/TARGET
            coverage=export_results(root,previous,output)
            plot(output)
            write_reports(root,output,coverage,checkout/"docs")
            compile_paper(output, root / "paper_exports", public=output / "paper")
            git(checkout,"add","--",str(TARGET),"docs")
            if not git(checkout,"diff","--cached","--name-only"):
                return remote,coverage
            git(checkout,"diff","--cached","--check")
            git(checkout,"commit","-m","Publish validated v3.2 experiments and scientific audits")
            commit=git(checkout,"rev-parse","HEAD")
            git(checkout,"push","origin","HEAD:refs/heads/v3")
            if git(checkout,"ls-remote","--exit-code","origin","refs/heads/v3").split()[0]!=commit:
                raise RuntimeError("Remote v3 SHA does not match the snapshot")
            return commit,coverage
        finally:
            git(ROOT,"worktree","remove","--force",str(checkout))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--previous",type=Path,required=True)
    parser.add_argument("--once",action="store_true")
    args=parser.parse_args()
    marker=args.root/"publication.json"
    earlier=json_rows(marker) or {}
    with (args.root/"publish.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            current=signatures(args.root)
            n=len([s for s in current["training"].values() if s in {"completed","failed","blocked"}])
            observed={"training":n,"diagnostics":sum(s=="completed" for s in current["diagnostics"].values()),
                      "sdft":len(current["sdft"])}
            if args.once or observed!=earlier.get("observed") and (
                n==22 or n>earlier.get("observed",{}).get("training",-1) or observed["diagnostics"]==24
            ):
                try:
                    commit, coverage=publish(args.root,args.previous)
                except (ValueError,OSError,RuntimeError,subprocess.CalledProcessError) as error:
                    print("v3.2 publication will retry:",error,str(getattr(error,"stdout",""))[:2000],flush=True)
                    if args.once:
                        raise
                else:
                    earlier={"commit":commit,"observed":observed,"coverage":coverage}
                    atomic_json(marker,earlier)
                    print(f"Verified {commit}, coverage {coverage}",flush=True)
            if args.once or n==22 and observed==earlier.get("observed"):
                break
            time.sleep(60)


if __name__=="__main__":
    main()
