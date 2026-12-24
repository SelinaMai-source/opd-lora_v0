"""ACL Main result tables. Read completed runs only, never select a model or λ."""
from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
import statistics as stats

from scripts.acl_plan import (BASELINES, CALIBRATION, CORE, DESIGN, EXTRA_SEEDS, GROUPS,
                              ORDER_SEED, OURS, SEEDS, STREAMS, TRANSFER)
from scripts.v4_review import mechanisms

MAIN = ("seen_avg_score", "historical_accuracy", "learning_accuracy", "bwt",
        "total_training_seconds", "rollout_sampled_examples")
APPENDIX = ("diagonal_drop", "token_f1_mean", "rouge_l_mean", "seen_avg_task_aware_score", "peak_gpu_gib")
LAMBDA_SOURCE = {0.2: "stage1", **{v: k for k, v in CALIBRATION.items()}}
FIVE = (*SEEDS, *EXTRA_SEEDS)


def paired(ours, control):
    """Exact empirical bootstrap distribution and two-sided signed-rank sign permutations."""
    if len(ours) != 5 or len(control) != 5:
        raise ValueError("Expected five paired observations")
    # Suppress floating-point noise in equal strict accuracy scores and tied ranks.
    delta = [round(a - b, 12) for a, b in zip(ours, control)]
    boot = sorted(math.fsum(sample) / 5 for sample in itertools.product(delta, repeat=5))
    low, high = (boot[math.ceil(p * len(boot)) - 1] for p in (0.025, 0.975))

    # Wilcox zero handling, midranks for ties, conditional on the absolute differences.
    nz = [d for d in delta if d]
    absolute = sorted(map(abs, nz))
    ranks = [absolute.index(abs(d)) + (1 + absolute.count(abs(d))) / 2 for d in nz]
    observed = abs(sum(math.copysign(rank, d) for rank, d in zip(ranks, nz)))
    extreme = sum(abs(sum(s * r for s, r in zip(signs, ranks))) >= observed
                  for signs in itertools.product((-1, 1), repeat=len(nz)))
    return dict(seeds=list(FIVE), paired_delta=delta, mean_delta=stats.fmean(delta), sd=stats.stdev(delta),
                wins=sum(d > 0 for d in delta), ties=delta.count(0), losses=sum(d < 0 for d in delta),
                bootstrap_ci95=[low, high], wilcoxon_n=len(nz),
                wilcoxon_p_two_sided=extreme / (2 ** len(nz)) if nz else None)


def _load(path):
    return json.loads(path.read_text())


def _read_run(directory, entry, expected_lambda):
    final = _load(directory / "final_metrics.json")
    if final["run_id"] != entry["run_id"] or final["final"]["eval.forgetting"] is not None:
        raise ValueError("Wrong result or peak forgetting reported with sparse evaluation")
    values = {k: final["final"]["eval." + k] for k in MAIN[:4] + APPENDIX[:-1]}
    training, peaks = [], []
    method = entry["method_id"]
    for i in range(len(entry["counts"])):
        folder = directory / f"segment_{i:03d}"
        train, ev = _load(folder / "train_metrics.json"), _load(folder / "eval_metrics.json")
        if ((method == OURS and train["lambda_opsd"] != expected_lambda)
                or (method in ("sddr_vanilla", "sddr_current_replay", "r_opsd") and train["lambda_opsd"] != 0.2)):
            raise ValueError("Cannot mix different λ values within a table")
        if type(train.get("rollout_sampled_examples")) is not int or train["rollout_sampled_examples"] < 0:
            raise ValueError("Missing or invalid rollout count")
        if not (train["training_seconds"] > 0 and ev["peak_gpu_bytes"] >= 0):
            raise ValueError("Invalid timing or memory evidence")
        training.append(train)
        peaks.append(ev["peak_gpu_bytes"])
    values["total_training_seconds"] = math.fsum(t["training_seconds"] for t in training)
    values["rollout_sampled_examples"] = sum(t["rollout_sampled_examples"] for t in training)
    values["peak_gpu_gib"] = max(peaks) / (2 ** 30)
    if method == "sers":
        values["sers_greedy_label_examples"] = sum(t["sers_greedy_label_examples"] for t in training)
    if not all(math.isfinite(v) for v in values.values()):
        raise ValueError("Non-finite metric")
    diagnostics = None
    if entry["diagnostics"]:
        diagnostics = mechanisms(training)
        for field in ("opsd_effective_examples", "opsd_skipped_scope", "opsd_skipped_quality",
                      "rollout_sampled_examples"):
            diagnostics[field] = sum(t[field] for t in training)
    return values, diagnostics


def _collect(stage1, main, selected_lambda):
    rows, diagnostics = {}, {}
    for group in ("stage1", *GROUPS):
        folder = stage1 if group == "stage1" else main / group
        if not (folder / "status.json").exists():
            continue
        states = _load(folder / "status.json")
        lam = 0.2 if group == "stage1" else CALIBRATION.get(group, selected_lambda)
        methods, seeds = DESIGN.get(group, ((*CORE, "sddr_current_replay"), SEEDS))
        for e in _load(folder / "manifest.json"):
            rid = e["run_id"]
            state = states[rid]
            if state["status"] != "completed":
                continue
            directory = Path(state["result_dir"]).resolve()
            if not directory.is_relative_to(folder.resolve()) or directory.name != rid:
                raise ValueError("Invalid result directory")
            key = group, e["method_id"], e["stream"], e["seed"]
            if (key in rows or key[1] not in methods or key[2] not in STREAMS or key[3] not in seeds
                    or e["experiment_group"] != ("phase0" if group == "stage1" else group)
                    or e.get("gate_profile", "strict") != "strict"
                    or e["backbone"] != ("qwen" if group == "qwen" else "llama")
                    or e["order_seed"] != (ORDER_SEED if group == "shuffled" else None)
                    or e["diagnostics"] != (group == "diagnostics")):
                raise ValueError("Mixed or duplicate result group")
            rows[key], evidence = _read_run(directory, e, lam)
            if evidence is not None:
                diagnostics[f"{key[1]}/{key[2]}/{key[3]}"] = evidence
    return rows, diagnostics


def _summary(rows):
    return {k: {"mean": stats.fmean(r[k] for r in rows), "sd": stats.stdev(r[k] for r in rows)}
            for k in rows[0]}


def _pareto(table):
    """Non-dominated time–accuracy points based on the matched three-seed means."""
    points = {name: {k: row[k]["mean"] for k in (MAIN[0], *MAIN[4:])} for name, row in table.items()}
    for point in points.values():
        a, t = point["seen_avg_score"], point["total_training_seconds"]
        point["frontier"] = not any(
            q["seen_avg_score"] >= a and q["total_training_seconds"] <= t
            and (q["seen_avg_score"] > a or q["total_training_seconds"] < t) for q in points.values())
        if "sft" in points:
            point["time_relative_to_sft"] = t / points["sft"]["total_training_seconds"]
    return points


def build_report(stage1: Path, main: Path, selected_lambda: float | None) -> dict:
    """Build publication tables without pooling orders, models, λ values or diagnostic runs."""
    if isinstance(selected_lambda, bool) or (selected_lambda is not None and selected_lambda not in LAMBDA_SOURCE):
        raise ValueError("Unknown replay-only λ")
    rows, diagnostics = _collect(Path(stage1), Path(main), selected_lambda)
    return aggregate(rows, diagnostics, selected_lambda)


def aggregate(rows, diagnostics, selected_lambda):
    """Preserve seed sets and condition boundaries in both offline and full reports."""
    measurements = {group: {} for group in ("stage1", *GROUPS)}
    completed = dict.fromkeys(measurements, 0)
    for (group, method, stream, seed), row in rows.items():
        completed[group] += 1
        # Calibration is reviewed using train monitors alone. Keep evaluation
        # results out of this report until the common weight is locked.
        if selected_lambda is not None or group == "stage1":
            measurements[group][f"{method}/{stream}/{seed}"] = row

    def source(method, seed):
        if seed in EXTRA_SEEDS:
            return "extra_seeds"
        if method == OURS:
            return LAMBDA_SOURCE[selected_lambda]
        return "baselines" if method in BASELINES else "stage1"

    tables, comparisons, pareto = {}, {}, {}
    sections = {"stage1": ((*CORE, "sddr_current_replay"), SEEDS)}
    if selected_lambda is not None:
        sections.update({group: DESIGN[group] for group in CALIBRATION})
        sections.update(main=((*BASELINES, *CORE), SEEDS), core=(CORE, FIVE),
                        qwen=(TRANSFER, SEEDS), shuffled=(TRANSFER, SEEDS))
    for section, (methods, seeds) in sections.items():
        tables[section] = {}
        for stream in STREAMS:
            table = tables[section][stream] = {}
            scores = {}
            for method in methods:
                samples = [rows.get((source(method, s) if section in ("main", "core") else section,
                                     method, stream, s)) for s in seeds]
                if any(r is None for r in samples):
                    continue  # Never reweight methods because of incomplete seed coverage.
                table[method] = _summary(samples)
                scores[method] = [r["seen_avg_score"] for r in samples]
            if section == "main" and len(table) == len(methods):
                pareto[stream] = _pareto(table)
            if section == "core" and OURS in scores and len(scores) > 1:
                comparisons[stream] = {k: paired(scores[OURS], v) for k, v in scores.items() if k != OURS}
    return dict(selected_lambda=selected_lambda, seeds=list(SEEDS), core_seeds=list(FIVE),
                completed=completed, measurements=measurements,
                tables=tables, core_comparisons=comparisons, pareto=pareto, mechanisms=diagnostics)


def _fmt(value):
    return "—" if value is None else f"{value:.4f}"


def render_report(report: dict) -> str:
    """Markdown companion to the JSON evidence. Summarize complete seed sets only."""
    locked = report["selected_lambda"]
    lines = ["# Experiment tables", "",
             "Scope selection at λ = 0.2. See the separate calibration analysis." if locked is None else
             f"Replay-only OPSD uses λ = {locked:g} in the paper tables. Ungated OPSD uses λ = 0.2.", "",
             "Entries are means ± sample SD over the specified seeds. Incomplete rows are omitted.",
             "Acc, Hist, Learn and BWT weight tasks equally. The 2T−1 schedule does not observe peak forgetting.",
             "Time is training time in seconds, excluding formal evaluations. Rollouts count sampled sequences including SERS infills.",
             "Token F1 and ROUGE-L average final examples. Task-aware accuracy averages tasks. Peak memory is allocated GPU memory.", ""]
    titles = dict(stage1="Stage 1 · λ = 0.2", calib050="Calibration · λ = 0.5", calib100="Calibration · λ = 1.0",
                  main="Table 1 · Llama · Order A", core="Table 2 · Five-seed ablation",
                  qwen="Table 3a · Qwen · Order A", shuffled="Table 3b · Llama · Order B")
    for section, streams in report["tables"].items():
        if not any(streams.values()):
            continue
        seeds = report["core_seeds"] if section == "core" else report["seeds"]
        lines.extend([f"## {titles[section]} · seeds {', '.join(map(str, seeds))}", ""])
        for fields, headings in [(MAIN, "Acc ↑ | Hist ↑ | Learn ↑ | BWT ↑ | Time ↓ | Rollouts ↓"),
                                 (APPENDIX, "Diagonal drop ↓ | Token F1 ↑ | ROUGE-L ↑ | Task-Aware Acc ↑ | Peak GiB ↓")]:
            lines.extend([f"| Stream | Method | {headings} |", "| --- | --- |" + " ---: |" * len(fields)])
            for stream, methods in streams.items():
                for name, row in methods.items():
                    cells = []
                    for field in fields:
                        digits = 1 if field in MAIN[4:] else 4
                        cells.append(f"{row[field]['mean']:.{digits}f} ± {row[field]['sd']:.{digits}f}")
                    lines.append(f"| {stream} | {name} | " + " | ".join(cells) + " |")
            lines.append("")
        for stream, methods in streams.items():
            if "sers" in methods:
                count = methods["sers"]["sers_greedy_label_examples"]
                lines.extend([f"{stream} SERS also makes {count['mean']:.1f} ± {count['sd']:.1f} greedy label generations.", ""])

    if report["core_comparisons"]:
        lines.extend(["## Five-seed pairs · Replay-only minus control", "",
                      "Percentile intervals enumerate all 5⁵ paired bootstrap resamples. The two-sided Wilcoxon test "
                      "excludes ties at zero, assigns mean ranks to equal magnitudes and enumerates sign patterns. "
                      "These exploratory tests are unadjusted. The smallest attainable two-sided p is 0.0625.", "",
                      "| Stream | Control | ΔAcc | Wins / 5 | Ties | 95% paired interval | Wilcoxon p |",
                      "| --- | --- | ---: | ---: | ---: | --- | ---: |"])
        for stream, methods in report["core_comparisons"].items():
            for name, row in methods.items():
                a, b = row["bootstrap_ci95"]
                lines.append(f"| {stream} | {name} | {row['mean_delta']:+.4f} | {row['wins']}/5 | "
                             f"{row['ties']} | [{a:+.4f}, {b:+.4f}] | {_fmt(row['wilcoxon_p_two_sided'])} |")
        lines.append("")
    if report["pareto"]:
        lines.extend(["## Training time and accuracy frontier · three seeds", ""])
        for stream, points in report["pareto"].items():
            frontier = sorted((k for k, v in points.items() if v["frontier"]),
                              key=lambda k: points[k]["total_training_seconds"])
            lines.append(f"- {stream}　" + " → ".join(frontier))
        lines.append("")
    if report["mechanisms"]:
        lines.extend(["## Gradient and divergence diagnostics · seed 456", "",
                      "Gradients use batches with nonzero norms. JSD and entropy use effective examples only. A dash indicates no observations.", "",
                      "| Method / Stream / Seed | Effective / sampled | Batches | Cosine | Negative fraction | Source | Effective / presented | JSD | Teacher entropy | Student entropy |",
                      "| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |"])
        for key, row in report["mechanisms"].items():
            for source in ("current", "compatible_replay", "incompatible_replay"):
                group = row[source]
                values = [_fmt(group[k].get("mean")) for k in ("jsd", "teacher_entropy", "student_entropy")]
                lines.append(f"| {key} | {row['opsd_effective_examples']}/{row['rollout_sampled_examples']} | "
                             f"{row['cosine']['n']} | {_fmt(row['cosine'].get('mean'))} | {_fmt(row['grad_cos_neg_frac'])} | "
                             f"{source} | {group['effective']}/{group['presented']} | " + " | ".join(values) + " |")
        lines.append("")
    return "\n".join(lines)
