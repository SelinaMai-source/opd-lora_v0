"""Audit the released CSV/JSON evidence without a model, GPU, or third-party packages.

Only count-derived metrics can be reconstructed from the per-task CSV. Auxiliary
metrics and costs are checked against per-run records, then re-aggregated.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean, stdev

ROOT = Path(__file__).resolve().parents[1] / "results/v4/acl_main"
SEEDS = [456, 789, 42]
FIVE = SEEDS + [2024, 2025]
STREAMS = {"instrdialog": (19, 950), "instrdialogpp": (38, 1890)}
CORE = ["r_ce", "u_ce", "sddr_ce", "sddr_vanilla", "sddr_replay"]
BASELINES = ["sft", "r_opsd", "sdft", "kpig", "forever", "sers", "clora", "slora"]
TRANSFER = ["r_ce", "sddr_ce", "forever", "sddr_replay"]
GROUPS = {
    "stage1": (CORE + ["sddr_current_replay"], SEEDS),
    "calib050": (["sddr_replay"], SEEDS),
    "calib100": (["sddr_replay"], SEEDS),
    "baselines": (BASELINES, SEEDS),
    "extra_seeds": (CORE, FIVE[3:]),
    "qwen": (TRANSFER, SEEDS),
    "shuffled": (TRANSFER, SEEDS),
    "diagnostics": (["r_opsd", "sddr_vanilla", "sddr_replay"], [456]),
}
MAIN = ("seen_avg_score", "historical_accuracy", "learning_accuracy", "bwt",
        "total_training_seconds", "rollout_sampled_examples")
EXTRA = ("diagonal_drop", "token_f1_mean", "rouge_l_mean", "seen_avg_task_aware_score", "peak_gpu_gib")
FOCUS = {"task636", "task576", "task611", "task1607", "task298", "task766", "task1500"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def compare(actual, expected, path):
    """Check both shape and values, reporting the first mismatching field."""
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and actual.keys() == expected.keys(), f"{path}: wrong keys")
        for key, value in expected.items():
            compare(actual[key], value, f"{path}/{key}")
    elif isinstance(expected, list):
        require(isinstance(actual, list) and len(actual) == len(expected), f"{path}: wrong length")
        for i, value in enumerate(expected):
            compare(actual[i], value, f"{path}/{i}")
    elif isinstance(expected, (float, int)):
        require(type(actual) in (float, int) and math.isfinite(actual)
                and math.isclose(actual, expected, abs_tol=1e-10, rel_tol=1e-12),
                f"{path}: got {actual}, expected {expected}")
    else:
        require(actual == expected, f"{path}: got {actual}, expected {expected}")


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def macro(acc, learn):
    change = [a - b for a, b in zip(acc[:-1], learn[:-1])]
    return (fmean(acc), fmean(acc[:-1]), fmean(learn), fmean(change),
            fmean(max(0, -x) for x in change))


def audit_runs(root, report):
    runs = read_csv(root / "runs.csv")
    tasks = defaultdict(list)
    for row in read_csv(root / "tasks.csv"):
        tasks[row["run_id"]].append(row)
    require(len(runs) == len(tasks) == len({r["run_id"] for r in runs}) == 170, "Run IDs")
    require(sum(map(len, tasks.values())) == 4845, "Task row count")
    expected = {(group, method, stream, seed) for group, (methods, seeds) in GROUPS.items()
                for method in methods for stream in STREAMS for seed in seeds}
    compare(report["completed"], dict(Counter(k[0] for k in expected)), "completed")
    compare(report["seeds"], SEEDS, "seeds")
    compare(report["core_seeds"], FIVE, "core_seeds")
    compare(report["selected_lambda"], 0.2, "lambda")
    values, orders, measurements = {}, {}, defaultdict(dict)
    for row in runs:
        rid = row["run_id"]
        group, method, stream, seed = key = row["group"], row["method"], row["stream"], int(row["seed"])
        require(key in expected and key not in values, f"{rid}: duplicate or unknown run")
        order = "B" if group == "shuffled" else "A"
        require(row["task_order"] == order and row["backbone"] == ("qwen" if group == "qwen" else "llama"),
                f"{rid}: protocol mismatch")
        data = sorted(tasks[rid], key=lambda t: int(t["task_index"]))
        n, total = STREAMS[stream]
        require(int(row["n_tasks"]) == n and [int(t["task_index"]) for t in data] == list(range(n)),
                f"{rid}: invalid task indices")
        signature = [(t["task"], int(t["n_eval"])) for t in data]
        require(len(dict(signature)) == n and sum(dict(signature).values()) == total
                and orders.setdefault((stream, order), signature) == signature, f"{rid}: task order or size")
        learn, acc = [], []
        for t in data:
            count = int(t["n_eval"])
            a, b = int(t["diagonal_strict_correct"]), int(t["final_strict_correct"])
            require(count > 0 and 0 <= a <= count and 0 <= b <= count, f"{rid}: invalid counts")
            learn.append(a / count)
            acc.append(b / count)
        require(acc[-1] == learn[-1], f"{rid}: last task")
        fields = MAIN + EXTRA + (("sers_greedy_label_examples",) if method == "sers" else ())
        metrics = {field: float(row[field]) for field in fields}
        for field, value in zip(MAIN[:4] + ("diagonal_drop",), macro(acc, learn)):
            compare(metrics[field], value, f"{rid}/{field}")
        sampled = sum(int(t["sampled"] or 0) for t in data)
        compare(metrics["rollout_sampled_examples"], sampled, f"{rid}/sampled")
        label = f"{method}/{stream}/{seed}"
        if group == "diagnostics":
            mechanism = report["mechanisms"][label]
            for field, source in (("rollout_sampled_examples", "sampled"), ("opsd_effective_examples", "effective"),
                                  ("opsd_skipped_scope", "skipped_scope"), ("opsd_skipped_quality", "skipped_quality")):
                compare(mechanism[field], sum(int(t[source]) for t in data), f"{rid}/{field}")
        measurements[group][label] = metrics
        values[key] = metrics
    for stream in STREAMS:
        a, b = orders[stream, "A"], orders[stream, "B"]
        require(sorted(a) == sorted(b) and a != b, f"{stream}: invalid permutation")
    compare(report["measurements"], measurements, "measurements")
    return values, tasks


def paired(ours, control):
    """Exhaustive paired bootstrap and signed-rank sign permutations for five seeds."""
    delta = [round(a - b, 12) for a, b in zip(ours, control)]
    boot = sorted(fmean(x) for x in itertools.product(delta, repeat=5))
    nz = [d for d in delta if d]
    ranks = [fmean(i for i, x in enumerate(sorted(map(abs, nz)), 1) if x == abs(d)) for d in nz]
    observed = abs(sum(math.copysign(r, d) for r, d in zip(ranks, nz)))
    extreme = sum(abs(sum(v)) >= observed for v in itertools.product(*[(-r, r) for r in ranks]))
    return dict(seeds=FIVE, paired_delta=delta, mean_delta=fmean(delta), sd=stdev(delta),
                wins=sum(d > 0 for d in delta), ties=delta.count(0), losses=sum(d < 0 for d in delta),
                bootstrap_ci95=[boot[math.ceil(p * len(boot)) - 1] for p in (0.025, 0.975)],
                wilcoxon_n=len(nz), wilcoxon_p_two_sided=extreme / 2 ** len(nz) if nz else None)


def build_tables(values):
    sections = {k: GROUPS[k] for k in ("stage1", "calib050", "calib100", "qwen", "shuffled")}
    sections.update(main=(BASELINES + CORE, SEEDS), core=(CORE, FIVE))
    tables, pairs = {}, {}
    for section, (methods, seeds) in sections.items():
        tables[section] = {}
        for stream in STREAMS:
            table = tables[section][stream] = {}
            scores = {}
            for method in methods:
                rows = []
                for seed in seeds:
                    group = section
                    if section in ("main", "core"):
                        group = "baselines" if method in BASELINES else "stage1"
                        if seed not in SEEDS:
                            group = "extra_seeds"
                    rows.append(values[group, method, stream, seed])
                table[method] = {k: dict(mean=fmean(r[k] for r in rows), sd=stdev(r[k] for r in rows))
                                 for k in rows[0]}
                scores[method] = [r["seen_avg_score"] for r in rows]
            if section == "core":
                pairs[stream] = {m: paired(scores["sddr_replay"], scores[m]) for m in CORE[:-1]}
    return tables, pairs


def audit_cap3(root, tasks):
    results = json.loads((root / "metrics.json").read_bytes())
    summary = json.loads((root / "summary.json").read_bytes())
    arms = ("CE", "Replay", "Cap3")
    scores = {arm: {} for arm in arms}
    rows = read_csv(root / "tasks.csv")
    replay = read_csv(root / "replay.csv")
    require(len(rows) == len(replay) == 342 and summary["completed"] == 3, "Cap3 coverage")
    order = None
    for seed, arm in itertools.product(map(str, SEEDS), arms):
        expected = results["runs"][seed][arm]
        rid = expected["run_id"]

        def select(records):
            subset = [r.copy() for r in records if r["seed"] == seed and r["arm"] == arm]
            subset.sort(key=lambda r: int(r["stage"]))
            require([int(r["stage"]) for r in subset] == list(range(38)), f"{rid}: stages")
            return subset

        data, stages = select(rows), select(replay)
        names = [t["task"] for t in data]
        signature = [(t["task"], int(t["n"])) for t in data]
        if order is None:
            order = signature
        require(signature == order and len(set(names)) == 38 and sum(dict(order).values()) == 1890,
                f"{rid}: unpaired tasks")
        acc, learn = [float(t["acc"]) for t in data], [float(t["learn"]) for t in data]
        metrics = macro(acc, learn)
        label = ("Acc", "Hist", "Learn", "BWT", "focus_acc")
        s = scores[arm][seed] = dict(zip(label[:4], metrics))
        s["focus_acc"] = fmean(acc[names.index(t)] for t in FOCUS)
        if arm == "Cap3":
            require(rid not in tasks, f"{rid}: Cap3 in main results")
            measured = summary["measurements"]["sddr_replay/instrdialogpp"][seed]
            for field, value in zip(MAIN[:4] + ("diagonal_drop",), metrics):
                compare(measured[field], value, f"{rid}/{field}")
        else:
            method = "sddr_ce" if arm == "CE" else "sddr_replay"
            require(rid == f"v4_shuffled_{method}_instrdialogpp_seed{seed}", f"{rid}: control")
            for t in tasks[rid]:
                i, n = int(t["task_index"]), int(t["n_eval"])
                require(signature[i] == (t["task"].split("_")[0], n), f"{rid}: control order")
                compare(acc[i], int(t["final_strict_correct"]) / n, f"{rid}/acc/{i}")
                compare(learn[i], int(t["diagonal_strict_correct"]) / n, f"{rid}/learn/{i}")
        for i, (task, stage) in enumerate(zip(data, stages)):
            name, n = signature[i]
            compare(expected["tasks"][name], dict(n=n, acc=acc[i], learn=learn[i]), f"{rid}/{name}")
            require(name == stage["task"] and int(task["focus"]) == int(name in FOCUS), f"{rid}/{name}")
            allocation = json.loads(stage["allocation"])
            top = max(allocation.values(), default=0)
            require(set(allocation) <= set(names[:i]) and all(type(x) is int and x > 0 for x in allocation.values())
                    and sum(allocation.values()) == (11 if i else 0), f"{rid}/{i}: replay budget or source")
            if arm == "Cap3" and i:
                require(top <= max(3, math.ceil(11 / i)), f"{rid}/{i}: cap exceeded")
            del stage["seed"], stage["arm"]
            stage["allocation"] = allocation
            for key in ("stage", "top_count", "sources", "sampled", "redistributed", "effective", "focus_replays"):
                stage[key] = int(stage[key])
            focus = sum(allocation.get(t, 0) for t in FOCUS)
            require((top, len(allocation), focus) == (stage["top_count"], stage["sources"], stage["focus_replays"])
                    and 0 <= stage["effective"] <= stage["sampled"] <= 11, f"{rid}/{i}: replay statistics")
        compare(expected["stages"], stages, f"{rid}/stages")
        tail = stages[-5:]
        s.update(sampled=sum(t["sampled"] for t in stages), effective=sum(t["effective"] for t in stages),
                 late_top_share=fmean(t["top_count"] / 11 for t in tail),
                 late_sources=fmean(t["sources"] for t in tail), late_focus=sum(t["focus_replays"] for t in tail),
                 late_sampled=sum(t["sampled"] for t in tail), late_effective=sum(t["effective"] for t in tail))
        compare(expected["scores"], s, f"{rid}/scores")
    for arm, runs in scores.items():
        means = {k: fmean(r[k] for r in runs.values()) for k in runs["456"]}
        compare(results["means"][arm], means, f"{arm}/means")
        if arm != "Cap3":
            diff = {seed: {k: scores["Cap3"][seed][k] - r[k] for k in label}
                    for seed, r in runs.items()}
            compare(results["cap3_minus"][arm], dict(
                by_seed=diff, wins=sum(d["Acc"] > 0 for d in diff.values()),
                mean={k: fmean(d[k] for d in diff.values()) for k in label},
                sd={k: stdev(d[k] for d in diff.values()) for k in label}), f"Cap3 minus {arm}")
    return results["cap3_minus"]["Replay"]["mean"]["Acc"]


def write_latex(tables, destination):
    """Emit one floating table per file. The enclosing document supplies graphicx."""
    destination.mkdir(parents=True, exist_ok=True)
    for number, section, title in (("1", "main", "Llama, order A, three seeds"),
                                   ("2", "core", "Llama, order A, five seeds"),
                                   ("3a", "qwen", "Qwen, order A, three seeds"),
                                   ("3b", "shuffled", "Llama, order B, three seeds")):
        lines = [r"\begin{table*}[t]", r"\centering", r"\resizebox{\linewidth}{!}{%",
                 r"\begin{tabular}{@{}lrrrrrr@{}}", r"\hline",
                 r"Method & Acc & Hist & Learn & BWT & Time (s) & Rollouts \\"]
        for stream, name in (("instrdialog", "InstrDialog"), ("instrdialogpp", "InstrDialog++")):
            lines += [r"\hline", r"\multicolumn{7}{l}{\textbf{" + name + r"}} \\", r"\hline"]
            for method, row in tables[section][stream].items():
                cells = [r"\texttt{" + method.replace("_", r"\_") + "}"]
                for k in MAIN:
                    digits = 4 if k in MAIN[:4] else 1
                    cells.append(("$%.*f" + r"\pm" + "%.*f$") % (digits, row[k]["mean"], digits, row[k]["sd"]))
                lines.append(" & ".join(cells) + r" \\")
        lines += [r"\hline", r"\end{tabular}%", "}", r"\caption{" + title
                  + r". Mean $\pm$ sample standard deviation. Accuracy metrics are fractions.}",
                  r"\label{tab:" + section + "}", r"\end{table*}", ""]
        (destination / f"table{number}.tex").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Directory containing report.json and runs.csv")
    parser.add_argument("--latex", type=Path, metavar="DIR", help="Write four LaTeX tables after all checks pass")
    args = parser.parse_args()
    try:
        report = json.loads((args.root / "report.json").read_bytes())
        values, tasks = audit_runs(args.root, report)
        tables, pairs = build_tables(values)
        compare(report["tables"], tables, "tables")
        compare(report["core_comparisons"], pairs, "core_comparisons")
        delta = audit_cap3(args.root / "order_b_cap3", tasks)
        print("Verified 170 runs, 4,845 task records, Tables 1/2/3a/3b and eight paired comparisons.")
        print(f"Verified 3 separate Cap3 runs and 6 controls. Cap3 minus Replay-only: {delta * 100:+.2f} pp.")
        if args.latex:
            write_latex(tables, args.latex)
            print(f"Wrote four tables to {args.latex}. Include graphicx in the LaTeX preamble.")
    except (KeyError, TypeError, ValueError, OSError, csv.Error, IndexError) as error:
        parser.exit(1, f"Verification failed: {error}\n")


if __name__ == "__main__":
    main()
