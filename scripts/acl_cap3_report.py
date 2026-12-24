"""Paired, CPU-only failure analysis. Never changes the ACL main tables."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import fmean, variance

SEEDS = (456, 789, 42)
ARMS = {"CE": "shuffled_sddr_ce", "Replay": "shuffled_sddr_replay", "Cap3": "cap3_sddr_replay"}
FOCUS = ("task636", "task576", "task611", "task1607", "task298", "task766", "task1500")
FIELDS = ("Acc", "Hist", "Learn", "BWT", "focus_acc")
OFFICIAL = ("seen_avg_score", "historical_accuracy", "learning_accuracy", "bwt")
PAIR = ("data_sha256", "model_sha256", "counts", "training_protocol_id", "evaluation_protocol_id")


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _load(path):
    return json.loads(path.read_bytes())


def _run(root, arm, seed, shared, catalog):
    rid = f"v4_{ARMS[arm]}_instrdialogpp_seed{seed}"
    path = root / "runs" / rid
    entry = _load(path / "registration.json")
    _check(entry["run_id"] == rid and entry["seed"] == seed and entry["order_seed"] == 2027
           and entry["backbone"] == "llama" and entry["stream"] == "instrdialogpp"
           and len(entry["counts"]) == 38 and sum(entry["counts"]) == 1890
           and all(entry[k] == v for k, v in catalog[rid].items()), f"Wrong registration: {rid}")
    aligned = [entry[k] for k in PAIR]
    _check(shared.setdefault("registration", aligned) == aligned, "Registration mismatch")
    final_path = path / "final_metrics.json"
    end = _load(final_path)["final"]
    _check(end["run_id"] == rid and end["segment_id"] == 37, f"Wrong final run: {rid}")
    # Match the full evaluation set, including every alternative reference.
    with gzip.open(path / "eval_debug/eval_segment_037.json.gz") as f:
        examples = json.load(f)["examples"]
    prompt_hash = hashlib.sha256()
    correct = Counter()
    seen = set()
    for e in examples:
        i, j = e["source_segment_id"], e["source_example_idx"]
        _check(0 <= i < 38 and 0 <= j < entry["counts"][i] and (i, j) not in seen,
               f"Missing or duplicate example: {rid}")
        seen.add((i, j))
        signature = [i, j, e["source_segment_name"], e["formatted_infer_prompt"], e["gold_outputs"]]
        prompt_hash.update(json.dumps(signature, ensure_ascii=False).encode())
        correct[i] += int(e["strict_match"])
    _check(len(seen) == 1890 and shared.setdefault("eval", prompt_hash.hexdigest()) == prompt_hash.hexdigest(),
           f"Unpaired evaluation: {rid}")

    counts = _load(path / "segment_037/eval_metrics.json")["extra"]["task_counts"]
    tasks, stages, history, names = {}, [], {}, []
    for i, n in enumerate(entry["counts"]):
        segment = path / f"segment_{i:03d}"
        t = _load(segment / "train_metrics.json")
        log = t["replay_log"]
        name = log["segment_name"].split("_")[0]
        _check(log["segment_id"] == i and name not in tasks, f"Task order: {rid}/{i}")
        pair = [log[k] for k in ("segment_name", "current_ids", "memory_ids", "compatible_task_ids",
                                 "replay_insertion_positions")] + [t["holdout_audit"]["holdout_indices"]]
        _check(shared.setdefault((seed, i), pair) == pair, f"Unpaired training: {rid}/{i}")
        sampled = t["rollout_sampled_examples"]
        effective = t["opsd_effective_examples"]
        _check(log["sddr_tau"] == .1 and log["sddr_epsilon"] == .25 and log["strategy"] == "sddr"
               and t["lambda_opsd"] == (0 if arm == "CE" else .2)
               and (arm == "CE" or t["gate_scope"] == "compat_replay")
               and 0 <= effective <= sampled and sampled - effective == t["opsd_skipped_quality"],
               f"SDDR/OPSD mismatch: {rid}/{i}")
        draw = Counter(history[h] for h in log["replay_example_sha256"])
        size = 11 if i else 0
        cap = max(3, math.ceil(11 / i)) if i else 0
        top = max(draw.values(), default=0)
        _check(dict(draw) == {int(k): v for k, v in log["replay_task_counts"].items()}
               and sum(draw.values()) == log["n_replay"] == size and log["n_current"] == 45
               and t["batches"] == (28 if i else 23) and (arm != "Cap3" or top <= cap),
               f"Invalid replay allocation: {rid}/{i}")
        if arm == "Cap3":
            _check(log.get("sddr_task_cap") == 3 and log.get("sddr_effective_task_cap") == cap
                   and log.get("sddr_cap_relaxed") == (i in {1, 2, 3}), f"Missing cap audit: {rid}/{i}")
        for h in log["memory_ids"]:
            _check(history.setdefault(h, i) == i, f"Ambiguous replay ID: {rid}/{i}")
        allocation = {names[j]: draw[j] for j in sorted(draw)}
        stages.append(dict(stage=i, task=name, top_count=top, sources=len(draw), sampled=sampled,
                           redistributed=len(log.get("sddr_overflow_draw_indices", [])),
                           effective=effective, focus_replays=sum(allocation.get(x, 0) for x in FOCUS),
                           allocation=allocation))
        names.append(name)
        diag = _load(segment / "eval_metrics.json")["extra"]["task_counts"][str(i)]
        last = counts[str(i)]
        _check(diag["n"] == last["n"] == n and correct[i] == last["strict_correct"],
               f"Final evaluation mismatch: {rid}/{i}")
        tasks[name] = dict(n=n, learn=diag["strict_correct"] / n, acc=correct[i] / n)
    acc = [x["acc"] for x in tasks.values()]
    learn = [x["learn"] for x in tasks.values()]
    scores = dict(Acc=fmean(acc), Hist=fmean(acc[:-1]), Learn=fmean(learn),
                  BWT=fmean(acc[:-1]) - fmean(learn[:-1]), focus_acc=fmean(tasks[x]["acc"] for x in FOCUS))
    for k, metric in zip(FIELDS, OFFICIAL):
        _check(math.isclose(scores[k], end["eval." + metric], abs_tol=1e-10), f"{rid}: {k}")
    tail = stages[-5:]
    scores.update(sampled=sum(x["sampled"] for x in stages), effective=sum(x["effective"] for x in stages),
                  late_top_share=fmean(x["top_count"] / 11 for x in tail),
                  late_sources=fmean(x["sources"] for x in tail),
                  late_focus=sum(x["focus_replays"] for x in tail),
                  late_sampled=sum(x["sampled"] for x in tail), late_effective=sum(x["effective"] for x in tail))
    # The compact release schema uses source aliases for its historical git_sha field.
    return dict(run_id=rid, git_sha=entry["source"], config_sha256=entry["config_sha256"],
                final_sha256=hashlib.sha256(final_path.read_bytes()).hexdigest(),
                scores=scores, tasks=tasks, stages=stages)


def _mean(rows):
    return {key: fmean(r[key] for r in rows) for key in rows[0]}


def _markdown(runs, means, deltas):
    d = deltas["Replay"]
    effect = d["mean"]["Acc"]
    lines = [
        "# Failure analysis · Per-task replay cap on Order B", "",
        f"Across three seeds, Cap3 changed final accuracy by **{100*effect:+.2f} percentage points** "
        f"relative to Replay, with improvements in {d['wins']}/3 seeds. The mean difference from CE was "
        f"{100*deltas['CE']['mean']['Acc']:+.2f} percentage points.", "",
        "This follow-up changes only the per-task replay cap in SDDR Replay. Table 3b remains unchanged. "
        "All three conditions use Llama 3.1 8B Instruct on InstrDialog++ with order B, τ = 0.1 and ε = 0.25. "
        "CE denotes SDDR with cross-entropy, Replay denotes replay-only OPSD, and Cap3 adds the cap to Replay. "
        "Stage 0 has no replay. To keep 11 replay slots per subsequent stage, the cap is 11, 6 and 4 at stages "
        "1, 2 and 3, respectively, and 3 from stage 4 onward.", "",
        "At each stage, SDDR first samples a replay schedule using the current model's monitor scores. "
        "Cap3 retains the earliest draws from each source up to its limit. For overflow slots, it samples "
        "without replacement from sources with remaining capacity using the same SDDR rule. "
        "Subsequent stages use the updated trajectory and can draw different examples.", "",
        "## Final metrics", "",
        "Acc, Hist and Learn are unweighted task means in percent. BWT is in percentage points. "
        "The seven focus tasks were selected post hoc because Replay trailed CE by over 25 percentage points "
        "in final accuracy on each in the original order B comparison. They are not an independent validation set.", "",
        "| Seed | Condition | Acc | Hist | Learn | BWT | Focus Acc | Effective OPSD / sampled |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    groups = [(s, {a: runs[s][a]["scores"] for a in ARMS}) for s in SEEDS] + [("Mean", means)]
    for s, row in groups:
        for a, x in row.items():
            cells = " | ".join(f"{100*x[k]:.2f}" for k in FIELDS)
            lines.append(f"| {s} | {a} | {cells} | {x['effective']:.1f} / {x['sampled']:.1f} |")
    lines += ["", "## Paired differences", "", "Cap3 minus the same-seed control, in percentage points.", "",
              "| Seed | Control | ΔAcc | ΔHist | ΔLearn | ΔBWT | ΔFocus Acc |",
              "|---:|---|---:|---:|---:|---:|---:|"]
    for a, pair in deltas.items():
        for s, row in [*pair["by_seed"].items(), ("Mean", pair["mean"])]:
            lines.append(f"| {s} | {a} | " + " | ".join(f"{100*row[k]:+.2f}" for k in FIELDS) + " |")
    lines += ["", "## Seven focus tasks", "", "Mean final accuracy across seeds in percent. The last column is in percentage points.", "",
              "| Task | CE | Replay | Cap3 | Cap3 − Replay |", "|---|---:|---:|---:|---:|"]
    for t in FOCUS:
        c, r, b = (100*fmean(runs[s][a]["tasks"][t]["acc"] for s in SEEDS) for a in ARMS)
        lines.append(f"| {t} | {c:.2f} | {r:.2f} | {b:.2f} | {b-r:+.2f} |")
    lines += ["", "## Replay in the final five stages", "",
              "For stages 33–37, top share averages the largest single-source count divided by 11. "
              "Sources is the mean number of distinct source tasks per stage. Focus draws and OPSD counts "
              "are totals over the five stages. Mean rows average over seeds.", "",
              "| Seed | Condition | Top share | Sources | Focus draws / 55 | Effective OPSD / sampled |",
              "|---:|---|---:|---:|---:|---:|"]
    for s, row in groups:
        for a, x in row.items():
            lines.append(f"| {s} | {a} | {x['late_top_share']:.2%} | {x['late_sources']:.2f} | "
                         f"{x['late_focus']:.1f} | {x['late_effective']:.1f} / {x['late_sampled']:.1f} |")
    lines += ["", "For each seed, the run audit matched current examples, memory pools, monitor splits, replay "
              "insertion positions and 1,890 final prompts with their references. The cap can change the replay "
              "content, subsequent monitor feedback and distillation examples. All three seeds use the same "
              "task order. These differences estimate the overall effect of the cap for this order. "
              "Because τ is fixed across conditions, they cannot isolate its causal effect.", "",
              "[Per-task data](tasks.csv) · [Stage allocations](replay.csv) · [Metrics](metrics.json)", ""]
    return "\n".join(lines)


def _csv(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def report(output: Path, from_metrics: Path | None = None):
    """Use compact evidence or validate the nine fresh runs before writing any files."""
    if from_metrics is None:
        catalog = _load(Path(__file__).resolve().parents[1] / "configs/registrations.json")
        shared = {}
        runs = {s: {a: _run(output, a, s, shared, catalog) for a in ARMS} for s in SEEDS}
        identity = dict(eval_sha256=shared["eval"], data_sha256=shared["registration"][0],
                        model_sha256=shared["registration"][1])
    else:
        saved = _load(from_metrics)
        runs = {s: saved["runs"][str(s)] for s in SEEDS}
        identity = {k: saved[k] for k in ("eval_sha256", "data_sha256", "model_sha256")}
        for seed, group in runs.items():
            _check(group.keys() == ARMS.keys(), f"Missing or extra arm for seed {seed}")
            for arm, run in group.items():
                _check(run["run_id"] == f"v4_{ARMS[arm]}_instrdialogpp_seed{seed}"
                       and len(run["tasks"]) == len(run["stages"]) == 38,
                       f"Incomplete metrics for {arm}, seed {seed}")
    means = {a: _mean([runs[s][a]["scores"] for s in SEEDS]) for a in ARMS}
    pairs = {}
    for a in ("Replay", "CE"):
        diff = {s: {k: runs[s]["Cap3"]["scores"][k] - runs[s][a]["scores"][k] for k in FIELDS} for s in SEEDS}
        pairs[a] = dict(by_seed=diff, mean=_mean(list(diff.values())),
                        wins=sum(v["Acc"] > 1e-12 for v in diff.values()),
                        # Match the original Python 3.10 rounding of sample variance before sqrt.
                        sd={k: math.sqrt(variance(v[k] for v in diff.values())) for k in FIELDS})
    tasks, stages = [], []
    for s, group in runs.items():
        for a, run in group.items():
            for i, (t, row) in enumerate(run["tasks"].items()):
                tasks.append(dict(seed=s, arm=a, stage=i, task=t, focus=int(t in FOCUS), **row))
            for stage in run["stages"]:
                row = dict(seed=s, arm=a, **stage)
                row["allocation"] = json.dumps(row["allocation"], sort_keys=True)
                stages.append(row)
    summary = dict(runs=runs, means=means, cap3_minus=pairs, **identity)
    data = {"tasks.csv": _csv(tasks), "replay.csv": _csv(stages),
            "metrics.json": json.dumps(summary, allow_nan=False, indent=2) + "\n",
            "report.md": _markdown(runs, means, pairs)}
    out = output / "order_b_cap3"
    if from_metrics is not None and out.resolve() == from_metrics.resolve().parent:
        raise ValueError("Choose a separate output directory to preserve the source evidence")
    out.mkdir(parents=True, exist_ok=True)
    for name, text in data.items():
        tmp = out / (name + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(out / name)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs"),
                        help="Root containing runs/. Reports go under order_b_cap3/ here.")
    parser.add_argument("--from-metrics", type=Path, metavar="PATH",
                        help="Use a saved metrics.json instead of reading fresh run logs")
    args = parser.parse_args()
    report(args.output, args.from_metrics)
    print(args.output / "order_b_cap3/report.md")
