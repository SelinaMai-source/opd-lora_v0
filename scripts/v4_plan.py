"""One active 36-run screen and a conditional 112-run follow-up."""
import json
from pathlib import Path
import statistics

from scripts import run_v31_queue as engine
from scripts.v4_review import digest

SEEDS = (456, 789, 42)
EXTRA_SEEDS = (123, 2027)
ORDER_SEED = 2027
STREAMS = ("instrdialog", "instrdialogpp")
BASELINES = ("sft", "inscl", "kpig", "clora", "gorp", "forever", "sdft")
CORE = ("r_ce", "u_ce", "sddr_ce")
GROUPS = ("baselines", "extra_seeds", "qwen", "shuffled", "diagnostics")
GATE_PROFILES = {"strict": (True, 0), "short8": (True, 8), "no_f1": (False, 0), "short8_no_f1": (False, 8)}


def planned_runs(group, winner="REVIEWED_SCOPE"):
    methods, seeds = {
        "baselines": (BASELINES, SEEDS),
        "extra_seeds": (CORE + (winner,), EXTRA_SEEDS),
        "qwen": (CORE + (winner,), SEEDS),
        "shuffled": (CORE + (winner,), SEEDS),
        "diagnostics": (("r_opsd", "sddr_vanilla", winner), (456,)),
    }[group]
    return [dict(group=group, method_id=name, stream=stream, seed=seed,
                 backbone="qwen" if group == "qwen" else "llama",
                 order_seed=ORDER_SEED if group == "shuffled" else None,
                 diagnostics=group == "diagnostics")
            for seed in seeds for name in methods for stream in STREAMS]


def model_files(backbone):
    if backbone == "qwen":
        return json.loads(Path(__file__).with_name("v4_qwen_files.json").read_text())
    if backbone != "llama":
        raise ValueError("Unknown v4 backbone")
    ref = Path(__file__).resolve().parents[1] / "results/v3c_reproduction/runs"
    return json.loads((ref / "v3c_repro_R_ce_instrdialog_seed42/run_metadata.json").read_text())[
        "model_and_tokenizer_files"]


def stage2_plan(entries):
    return dict(stage=2, status="requires_stage1_review", stage1_manifest=digest(entries),
                models={name: digest(model_files(name)) for name in ("llama", "qwen")},
                runs=[r for group in GROUPS for r in planned_runs(group)])


def paired_effects(measurements, winner, seeds):
    effects = {}
    for stream in STREAMS:
        ours = measurements.get(winner + "/" + stream, {})
        for control in CORE:
            other = measurements.get(control + "/" + stream, {})
            if all(str(s) in ours and str(s) in other for s in seeds):
                delta = [ours[str(s)]["seen_avg_score"] - other[str(s)]["seen_avg_score"] for s in seeds]
                effects[stream + "_vs_" + control] = dict(seeds=seeds, paired_delta=delta,
                    mean_delta=statistics.mean(delta), sd=statistics.stdev(delta),
                    wins=sum(d > 0 for d in delta))
    return effects


def combined_report(root, stage1, winner):
    """Never pool across models, orders, diagnostics or gate profiles."""
    folder = root / "stage2"
    report = dict(winner=winner, stage1_digest=digest(stage1), groups={})
    for group in GROUPS:
        path = folder / group / "summary.json"
        if not path.is_file():
            continue
        summary = json.loads(path.read_text())
        record = {"completed": summary["completed"], "complete": summary["complete"]}
        rows = summary["measurements"]
        if group == "extra_seeds":
            combined = {label: {**stage1["measurements"][label], **values}
                        for label, values in rows.items()}
            seeds = SEEDS + EXTRA_SEEDS
            record["five_seed_accuracy"] = {}
            for label, values in combined.items():
                if set(values) == set(map(str, seeds)):
                    scores = [values[str(s)]["seen_avg_score"] for s in seeds]
                    record["five_seed_accuracy"][label] = dict(seeds=seeds, scores=scores,
                            mean=statistics.mean(scores), sd=statistics.stdev(scores))
            record["comparisons"] = paired_effects(combined, winner, seeds)
        elif group in ("qwen", "shuffled"):
            record["comparisons"] = paired_effects(rows, winner, SEEDS)
        elif group == "diagnostics":
            record["mechanisms"] = summary["mechanisms"]
        report["groups"][group] = record
    engine.atomic_json(folder / "report.json", report)
