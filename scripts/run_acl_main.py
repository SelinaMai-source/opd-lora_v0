"""Register the 134 ACL Main runs, then release calibration and follow-up separately."""
from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import signal
import subprocess

import yaml
from scripts import run_v31_queue as engine, run_v4
from scripts.acl_metrics import build_report, render_report
from scripts.acl_plan import (CALIBRATION, FOLLOWUP, GROUPS, ORDER_SEED, WEIGHTS,
                              configs, planned_runs)
from scripts.acl_review import calibration_review, read, review_screen, review_weight, validated_summary
from scripts.v4_order import prepare_order
from scripts.v4_plan import model_files
from scripts.v4_review import digest


def verify_assets(base, datasets, stage1):
    expected = {k: model_files(k) for k in ("llama", "qwen")}
    for key, var in (("llama", "OPD_MODEL_ROOT"), ("qwen", "OPD_QWEN_ROOT")):
        model = Path(os.environ[var]).resolve()
        if not model.is_relative_to(base) or engine.file_manifest(model, include_merges=key == "qwen") != expected[key]:
            raise ValueError(f"Unexpected {key} files")
    simcse = base / "models/sup-simcse-roberta-base"
    expected["simcse"] = read(Path(__file__).with_name("acl_simcse_files.json"))
    if {p.name: engine.sha256(p) for p in simcse.iterdir() if p.is_file()} != expected["simcse"]:
        raise ValueError("SERS encoder or tokenizer differs from registration")
    hashes = {k: digest(v) for k, v in expected.items()}
    original = run_v4.first_stage()
    if len(stage1) != len(original):
        raise ValueError("Expected the 36-run screen")
    for row, entry in zip(original, stage1):
        spec = datasets[row["stream"]]
        config = run_v4.config(row["method_id"], row["stream"], row["seed"], Path(spec["path"]).name)
        if (any(entry[k] != v for k, v in config["v31"].items())
                or entry["model_sha256"] != hashes["llama"] or entry["data_sha256"] != spec["sha256"]
                or entry["counts"] != [t["eval_count"] for t in spec["tasks"]]
                or yaml.safe_load(Path(entry["config"]).read_text()) != config):
            raise ValueError("Stage 1 differs from the canonical strict screen")
    return hashes


def register_plan(base, stage1, main, source=run_v4.ROOT):
    data = Path(os.environ["OPD_DATA_ROOT"]).resolve()
    if not data.is_relative_to(base):
        raise ValueError("Data must be local to this project")
    shuffled = base / "benchmark/v4_order_b"
    prepare_order(data, shuffled, ORDER_SEED)
    streams = {"A": (data, run_v4.validated_streams(data)), "B": (shuffled, run_v4.validated_streams(shuffled))}
    entries = read(stage1 / "manifest.json")
    assets = verify_assets(base, streams["A"][1], entries)
    runs = [row for group in GROUPS for row in planned_runs(group)]
    if len(runs) != 134 or len({row["run_id"] for row in runs}) != 134:
        raise ValueError("Incomplete or duplicate ACL matrix")
    plan = dict(git_sha=engine.git_head(source), stage1_manifest=digest(entries),
                models=assets, canonical=digest(streams["A"][1]), order_b=digest(streams["B"][1]),
                order_seed=ORDER_SEED, weights=list(WEIGHTS), requires_review_after=[0, 12],
                groups={g: sum(r["group"] == g for r in runs) for g in GROUPS}, runs=runs)
    run_v4.freeze(main / "plan.json", plan)
    return plan, streams


def register_group(main, group, streams, weight, source=run_v4.ROOT, clora_source=None):
    root = main / group
    for child in ("runs", "checkpoints", "logs", "caches"):
        (root / child).mkdir(parents=True, exist_ok=True)
    data, specs = streams["B" if group == "shuffled" else "A"]
    backbone = "qwen" if group == "qwen" else "llama"
    model = Path(os.environ["OPD_QWEN_ROOT" if group == "qwen" else "OPD_MODEL_ROOT"]).resolve()
    manifest = run_v4.register_configs(root, specs, model_files(backbone),
                                       configs(group, specs, weight), source=source)
    if group == "baselines" and source != run_v4.ROOT:
        manifest = clora_amendment(root, manifest, engine.git_head(source), engine.git_head(clora_source or run_v4.ROOT))
        if clora_source:
            manifest = slora_amendment(root, manifest, engine.git_head(source), engine.git_head(run_v4.ROOT))
    return manifest, data, model, source, clora_source


def clora_long_stream(entry):
    return entry["method_id"] == "clora" and entry["stream"] == "instrdialogpp"


def clora_amendment(root, manifest, original_sha, retry_sha):
    """Keep the initial registration intact. Change only the implementation revision."""
    entries, statuses = read(manifest), read(root / "status.json")
    affected = [e for e in entries if clora_long_stream(e)]
    if len(affected) != 3 or any(e["git_sha"] != original_sha for e in entries):
        raise ValueError("Unexpected original CLoRA registration")
    failures = [e["run_id"] for e in affected if any(
        a["git_sha"] == original_sha and a.get("oom") for a in statuses[e["run_id"]]["attempts"])]
    if not failures or any(statuses[e["run_id"]]["status"] == "completed" and
            statuses[e["run_id"]]["attempts"][-1]["git_sha"] != retry_sha for e in affected):
        raise ValueError("Requires a recorded OOM and no completed original CLoRA++ result")
    revised = [dict(e, git_sha=retry_sha) if clora_long_stream(e) else e for e in entries]
    path = root / "manifest.clora.json"
    run_v4.freeze(root / "clora_amendment.json", dict(
        original_sha=original_sha, retry_sha=retry_sha, original_manifest=digest(entries),
        revised_manifest=digest(revised), original_oom_runs=failures,
        run_ids=[e["run_id"] for e in affected],
        change="CLoRA InstrDialog++ only. Compute long-batch CE on non-ignored labels in FP32."))
    run_v4.freeze(path, revised)
    return path


def slora_amendment(root, manifest, original_sha, retry_sha):
    """Retain every completed cell, including the original successful SLoRA run."""
    entries, statuses = read(manifest), read(root / "status.json")
    candidates = [e for e in entries if e["method_id"] == "slora" and e["stream"] == "instrdialogpp"]
    if len(candidates) != 3 or any(e["git_sha"] != original_sha for e in candidates):
        raise ValueError("Unexpected SLoRA registration")
    targets, failures = [], []
    for e in candidates:
        rid = e["run_id"]
        state = statuses[rid]
        if any(a["git_sha"] == original_sha and a.get("oom") for a in state["attempts"]):
            failures.append(rid)
        if state["status"] == "completed" and state["attempts"][-1]["git_sha"] == original_sha:
            continue
        targets.append(rid)
    if not failures or not set(failures).issubset(targets):
        raise ValueError("Requires an unresolved original SLoRA OOM or its registered retry")
    revised = [dict(e, git_sha=retry_sha) if e["run_id"] in targets else e for e in entries]
    path = root / "manifest.slora.json"
    run_v4.freeze(root / "slora_amendment.json", dict(
        original_sha=original_sha, retry_sha=retry_sha, original_manifest=digest(entries),
        revised_manifest=digest(revised), original_oom_runs=failures, run_ids=targets,
        change="Remaining SLoRA InstrDialog++ runs. Use the same masked FP32 CE as the CLoRA recovery."))
    run_v4.freeze(path, revised)
    return path


def run_group(main, group, registration, approval):
    manifest, data, model, source, clora_source = registration
    root = main / group
    args = argparse.Namespace(manifest=manifest, stage="2", run_id=None, resume=True)
    entries = read(manifest)
    decision = main / ("screen_decision.json" if group in CALIBRATION else "lambda_decision.json")

    def guard(entry, registered, statuses):
        if (read(decision) != approval or entries != registered
                or entry["experiment_group"] != group or engine.git_dirty(run_v4.ROOT)):
            raise RuntimeError("Code, release decision or registration changed")

    with (root / "queue.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        def source_for(entry):
            if clora_long_stream(entry):
                return clora_source or run_v4.ROOT
            if clora_source and entry["method_id"] == "slora" and entry["stream"] == "instrdialogpp":
                applied = read(root / "slora_amendment.json")
                if entry["run_id"] in applied["run_ids"]:
                    return run_v4.ROOT
            return source

        engine.execute(root, data, model, args, before_run=guard, source_for=source_for)
        statuses = read(root / "status.json")
        run_v4.export_summary(root, entries, statuses)
        if not engine.STOP_AFTER_RUN:
            validated_summary(root, manifest=manifest)


def report(stage1, main):
    path = main / "lambda_decision.json"
    weight = read(path)["selected_lambda"] if path.exists() else None
    result = build_report(stage1, main, weight)
    engine.atomic_json(main / "report.json", result)
    tmp = main / "report.md.tmp"
    tmp.write_text(render_report(result))
    tmp.replace(main / "report.md")
    print(f"Completed {result['completed']}. Tables saved in {main / 'report.md'}", flush=True)


def run(args, base, stage1, main):
    if args.report_only:
        return report(stage1, main)
    if engine.git_dirty(run_v4.ROOT):
        raise RuntimeError("Use a clean revision for registration and execution")
    source = run_v4.ROOT
    clora_source = args.slora_recovery.resolve() if args.slora_recovery else None
    if clora_source:
        if (not clora_source.is_relative_to(base) or engine.git_dirty(clora_source)
                or engine.git_head(clora_source) != read(main / "baselines/clora_amendment.json")["retry_sha"]):
            raise ValueError("Expected the clean registered CLoRA checkout")
        changed = subprocess.check_output(["git", "-C", str(run_v4.ROOT), "diff", "--name-only",
            engine.git_head(clora_source), "HEAD", "--", "core", "baselines", "methods"], text=True)
        if changed.splitlines() != ["baselines/v4_subspace.py"]:
            raise ValueError("Unexpected changes in the SLoRA recovery")
    if args.clora_recovery:
        source = args.clora_recovery.resolve()
        if (source == run_v4.ROOT or not source.is_relative_to(base) or engine.git_dirty(source)
                or engine.git_head(source) != read(main / "plan.json")["git_sha"]):
            raise ValueError("Expected original clean registered source")
        changed = subprocess.check_output(["git", "-C", str(clora_source or run_v4.ROOT), "diff", "--name-only",
            engine.git_head(source), "HEAD", "--", "core", "baselines", "methods"], text=True)
        if set(changed.splitlines()) != {"core/models/base_model.py", "baselines/clora/method.py"}:
            raise ValueError("Unexpected training code changes")
    plan, streams = register_plan(base, stage1, main, source)
    jobs = {g: register_group(main, g, streams, None, source) for g in CALIBRATION}
    print(f"Registered {len(plan['runs'])} follow-up runs. Plan {digest(plan)}.", flush=True)
    if args.register_only:
        print("Registration only. Calibration has 12 configurations. The next 122 require lambda review.")
        return
    # The monitor, data and worker roots remain independent of the Stage 1 checkout.
    os.environ["OPD_RUN_ROOT"] = os.environ["RESULTS_ROOT"] = str(main)
    path = main / "screen_decision.json"
    if args.calibrate:
        if (main / "lambda_decision.json").exists():
            raise ValueError("Lambda already locked")
        decision = review_screen(stage1, plan, args.approve_summary)
        run_v4.freeze(path, decision)
        for group in CALIBRATION:
            run_group(main, group, jobs[group], decision)
            if engine.STOP_AFTER_RUN:
                return
        review = calibration_review(stage1, main, decision)
        run_v4.freeze(main / "calibration_review.json", review)
        print(f"Calibration paused for human review. Recommended lambda {review['recommended_lambda']}. "
              f"Review {review['review_digest']}.", flush=True)
        return report(stage1, main)

    decision = read(path)
    if review_screen(stage1, plan, decision["stage1_summary"]) != decision:
        raise ValueError("Screen decision changed")
    review = calibration_review(stage1, main, decision)
    if read(main / "calibration_review.json") != review:
        raise ValueError("Calibration report changed")
    approved = review_weight(review, args.selected_lambda, args.approve_calibration)
    run_v4.freeze(main / "lambda_decision.json", approved)
    jobs = {g: register_group(main, g, streams, args.selected_lambda, source, clora_source) for g in FOLLOWUP}
    for group in FOLLOWUP:
        run_group(main, group, jobs[group], approved)
        report(stage1, main)
        if engine.STOP_AFTER_RUN:
            return


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--register-only", action="store_true")
    mode.add_argument("--report-only", action="store_true")
    mode.add_argument("--calibrate", action="store_true")
    mode.add_argument("--followup", action="store_true")
    parser.add_argument("--approve-summary")
    parser.add_argument("--approve-calibration")
    parser.add_argument("--selected-lambda", type=float, choices=WEIGHTS)
    parser.add_argument("--clora-recovery", type=Path, metavar="ORIGINAL_CHECKOUT")
    parser.add_argument("--slora-recovery", type=Path, metavar="CLORA_CHECKOUT")
    args = parser.parse_args(argv)
    if args.slora_recovery and not args.clora_recovery:
        parser.error("SLoRA recovery is based on the preceding CLoRA amendment")
    if args.clora_recovery and not args.followup:
        parser.error("CLoRA recovery requires the approved follow-up mode")
    if args.calibrate != bool(args.approve_summary):
        parser.error("--calibrate needs the reviewed Stage 1 summary digest")
    if args.followup != bool(args.approve_calibration) or args.followup != (args.selected_lambda is not None):
        parser.error("--followup needs the calibration digest and one reviewed lambda")
    return args


def main():
    args = parse_args()
    base = Path(os.environ["ACL_ROOT"]).resolve()
    stage1 = Path(os.environ["OPD_RUN_ROOT"]).resolve()
    main = base / "runs/acl_main"
    if not stage1.is_relative_to(base) or stage1 == main or not main.resolve().is_relative_to(base):
        raise ValueError("Separate local roots are required")
    main.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGUSR1, engine.request_stop)
    with (main / "queue.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.calibrate or args.followup:
            with (stage1 / "queue.lock").open("r") as initial:
                fcntl.flock(initial, fcntl.LOCK_EX | fcntl.LOCK_NB)
                run(args, base, stage1, main)
        else:
            run(args, base, stage1, main)


if __name__ == "__main__":
    main()
