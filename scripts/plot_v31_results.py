"""Plot only measured v3.1 results from the normalized public numeric exports."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.export_v31_results import CORE_METRICS, METRICS, NAMES, ROOT
from scripts.v31_matrix import MAIN_SEEDS, EXTRA_SEEDS

STREAMS = ("instrdialog", "instrdialogpp")
STREAM_LABELS = ("InstrDialog", "InstrDialog++")
METHOD_NAMES = {
    "v3c_R_ce": "Random + CE", "v3c_P_ce": "PGDR + CE", "v3c_R_opsd": "Random + OPSD",
    "v3c_P_opsd": "PGDR + OPSD", "v3c_U_opsd": "Compat-uniform + OPSD",
    "v3c_U_ce": "Compat-uniform + CE",
    "no_replay_ce": "No replay + CE", "no_replay_ce_opsd": "No replay + OPSD",
    "dual_replay_related_only_ce_opsd": "Related only",
    "dual_replay_degraded_only_ce_opsd": "Degraded only",
    "sdft_reference_ema_adapter_forward_kl": "SDFT-LoRA EMA",
    "inscl_reference_local_tags_matched_memory": "InsCL local tags",
    "replay_perturbation_replace25_ce_opsd": "25% replacement",
    "replay_perturbation_replace50_ce_opsd": "50% replacement",
}


def save(fig, directory, name):
    for extension in ("pdf", "png"):
        fig.savefig(directory / f"{name}.{extension}", bbox_inches="tight", dpi=220)
    plt.close(fig)
    return name


def groups_plot(directory, name, methods, rows, metrics=CORE_METRICS):
    panels = {}
    for row in rows:
        if row["status"] != "complete" or row["method_id"] not in methods:
            continue
        scope = (row["training_protocol_id"], row.get("evaluation_protocol_id", ""), row["expected_n"])
        members = panels.setdefault(scope, {})
        identity = (row["stream"], row["method_id"])
        if identity in members:
            raise ValueError(f"Duplicate plotted cohort identity: {scope} {identity}")
        members[identity] = row
    if not panels:
        return None
    height = sum(max(5, len({m for _, m in data}) * .65) for data in panels.values())
    fig, axes = plt.subplots(2 * len(panels), len(metrics), figsize=(2.9 * len(metrics), height), squeeze=False)
    for panel_index, (scope, data) in enumerate(sorted(panels.items())):
        cohort_methods = [m for m in methods if any((stream, m) in data for stream in STREAMS)]
        names = [METHOD_NAMES.get(method, method) for method in cohort_methods]
        for i, stream in enumerate(STREAMS):
            for j, key in enumerate(metrics):
                ax = axes[2 * panel_index + i, j]
                for pos, method in enumerate(cohort_methods):
                    row = data.get((stream, method))
                    if row:
                        ax.errorbar(row[key + "_mean"], pos, xerr=row[key + "_sd"], fmt="o", capsize=3)
                ax.set_title(NAMES[key] if i == 0 else "")
                ax.set_yticks(range(len(cohort_methods)), names if j == 0 else [""] * len(names), fontsize=7)
                ax.set_ylim(len(names) - .5, -.5)
                ax.grid(axis="x", alpha=.25)
                if j == 0:
                    label = STREAM_LABELS[i]
                    if len(panels) > 1:
                        label += f"\n{scope[0]}\n{scope[1]}, n={scope[2]}"
                    ax.set_ylabel(label, fontsize=7)
    seed_sizes = sorted({scope[2] for scope in panels})
    fig.suptitle("Registered seed cohorts, mean ± sample SD (n=" + ", ".join(map(str, seed_sizes)) + ")")
    fig.tight_layout()
    return save(fig, directory, name)


def trajectories(directory, numeric_paths):
    if not numeric_paths:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), squeeze=False)
    for index, (stream, label) in enumerate(zip(STREAMS, STREAM_LABELS)):
        ax = axes[0, index]
        for record, path in numeric_paths:
            if record["stream"] != stream:
                continue
            stages = json.loads(path.read_text())["stages"]
            name = METHOD_NAMES.get(record["method_id"], record["method_id"])
            line, = ax.plot([t["stage"] + 1 for t in stages], [t["current_score"] for t in stages],
                            alpha=0.65, label=f"{name}, seed {record['seed']}")
            retained = [t for t in stages if t["historical_accuracy"] is not None]
            ax.plot([t["stage"] + 1 for t in retained], [t["historical_accuracy"] for t in retained],
                    color=line.get_color(), linestyle="--", alpha=0.65)
        ax.set(xlabel="Completed task", ylim=(0, 1), title=label)
        if ax.lines:
            ax.legend(fontsize=6)
    axes[0, 0].set_ylabel("Strict accuracy")
    fig.suptitle("Per-seed current task (solid) and historical accuracy (dashed)")
    fig.tight_layout()
    return save(fig, directory, "learning_and_retention")


def rate_plot(directory, by_group):
    def get(stream, method, rate):
        key = f"{method}_rho{rate}_fixed56_ce_opsd" if rate else "no_replay_rho00_fixed56_ce_opsd"
        return by_group.get((stream, key), {})
    if not any(get(stream, method, rate).get("status") == "complete" for stream in STREAMS
               for method in ("random", "pgdr") for rate in (0, 10, 20, 40)):
        return None
    fig, axes = plt.subplots(2, len(CORE_METRICS), figsize=(13, 5), squeeze=False)
    rates = (0, 10, 20, 40)
    for i, stream in enumerate(STREAMS):
        for j, metric in enumerate(CORE_METRICS):
            ax = axes[i, j]
            for method, color in (("random", "#24659c"), ("pgdr", "#ab5423")):
                rows = [get(stream, method, rate) for rate in rates]
                values = [r.get(metric + "_mean") for r in rows]
                sds = [r.get(metric + "_sd") for r in rows]
                points = [(rate, value, sd) for rate, value, sd in zip(rates, values, sds) if value is not None]
                if points:
                    x, y, error = zip(*points)
                    ax.errorbar(x, y, yerr=error, color=color, fmt="o", capsize=3, label=method.upper())
                    ax.plot(rates, [float("nan") if value is None else value for value in values], color=color)
            ax.set(xticks=rates, xlabel="Target replay (%)", title=NAMES[metric] if not i else "")
            if not j:
                ax.set_ylabel(STREAM_LABELS[i])
                if ax.lines:
                    ax.legend(fontsize=7)
    fig.suptitle("Fixed56, shared 0% condition, three seeds, mean ± sample SD")
    fig.tight_layout()
    return save(fig, directory, "fixed56_replay_rates")


def seed_sensitivity(directory, rows):
    data = {
        (r["stream"], r["method_id"], r["seed"]): r for r in rows
        if r["metrics_status"] == "complete" and r["training_protocol_id"] == "v31_fixed56" and r["target_rho"] == 0.2
    }
    seeds = MAIN_SEEDS + EXTRA_SEEDS
    if not data:
        return None
    from statistics import mean, stdev

    fig, axes = plt.subplots(2, len(CORE_METRICS), figsize=(13, 5), squeeze=False)
    for i, stream in enumerate(STREAMS):
        for j, metric in enumerate(CORE_METRICS):
            ax = axes[i, j]
            method_ids = ("random_rho20_fixed56_ce_opsd", "pgdr_rho20_fixed56_ce_opsd")
            for seed in seeds:
                values = [data.get((stream, key, seed), {}).get(metric) for key in method_ids]
                if all(v is not None for v in values):
                    ax.plot((0, 1), values, "-o", label=str(seed), alpha=0.62)
                else:
                    for k, value in enumerate(values):
                        if value is not None:
                            ax.plot(k, value, "o", alpha=0.62)
            for k, method in enumerate(method_ids):
                values = [data.get((stream, method, seed), {}).get(metric) for seed in seeds]
                if all(v is not None for v in values):
                    ax.errorbar(k + 0.07, mean(values), yerr=stdev(values), color="black", capsize=3, fmt="D")
            ax.set(xticks=(0, 1), xticklabels=("Random", "PGDR"), title=NAMES[metric] if not i else "")
            if not j:
                ax.set_ylabel(STREAM_LABELS[i])
                handles, labels = ax.get_legend_handles_labels()
                if labels:
                    ax.legend(fontsize=7)
    fig.suptitle("Fixed56 at 20%. Lines pair training seeds. Diamonds show five-seed mean ± sample SD when complete.")
    fig.tight_layout()
    return save(fig, directory, "fixed56_rho20_five_seed")


def perturbation(directory, by_group, costs):
    methods = ("dual_replay_full_matched_current_ce_opsd", "replay_perturbation_replace25_ce_opsd",
               "replay_perturbation_replace50_ce_opsd")
    by_group = {key: row for key, row in by_group.items()
                if row["training_protocol_id"] == "v3c_matched_current"}
    if not any(by_group.get((stream, method), {}).get("status") == "complete" for stream in STREAMS for method in methods):
        return None
    fig, axes = plt.subplots(2, len(CORE_METRICS), figsize=(13, 5), squeeze=False)
    for i, stream in enumerate(STREAMS):
        for j, metric in enumerate(CORE_METRICS):
            ax = axes[i, j]
            rates = []
            for rate, method in zip((0, 25, 50), methods):
                row = by_group.get((stream, method), {})
                if row.get("status") != "complete":
                    continue
                entries = [c for c in costs if c["stream"] == stream and c["method_id"] == method]
                observed = [c["replacement_actual"] / c["n_replay_actual"] for c in entries
                            if c.get("replacement_actual") is not None and c.get("n_replay_actual")]
                ax.errorbar(rate, row[metric + "_mean"], yerr=row[metric + "_sd"], fmt="o", capsize=3)
                rates.append(f"{rate}%\n" + (f"{100 * sum(observed) / len(observed):.1f}% actual" if observed else ""))
            ax.set(xticks=[rate for rate, method in zip((0, 25, 50), methods)
                           if by_group.get((stream, method), {}).get("status") == "complete"],
                   xticklabels=rates, title=NAMES[metric] if not i else "")
            if not j:
                ax.set_ylabel(STREAM_LABELS[i])
    fig.suptitle("Replay replacement, three seeds, mean ± sample SD")
    fig.tight_layout()
    return save(fig, directory, "replay_replacement")


def plot(root):
    agg = root / "aggregate"
    directory = root / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    rows = json.loads((agg / "mean_std_3seed.json").read_text())
    per_seed = json.loads((agg / "per_seed.json").read_text())
    costs = json.loads((agg / "costs.json").read_text())
    by_group = {(r["stream"], r["method_id"]): r for r in rows
                if r.get("evaluation_protocol_id") == "citb_multiref_strict_greedy_adaptive64_v3c"
                and r["expected_n"] == 3}
    measured = [
        (record, root / "runs" / (record.get("actual_run_id") or record["run_id"]) / "numeric.json")
        for record in per_seed if record["metrics_status"] == "complete"
    ]
    # Keep the per-stage plot readable. The full triangular matrices remain in numeric.json.
    fixed_methods = {"random_rho20_fixed56_ce_opsd", "pgdr_rho20_fixed56_ce_opsd"}
    curves = [
        (r, p) for r, p in measured
        if r["seed"] == MAIN_SEEDS[0] and r["method_id"] in (
            fixed_methods | {"v3c_P_opsd", "v3c_R_opsd", "no_replay_ce", "no_replay_ce_opsd"}
        )
    ]
    figures = [
        groups_plot(directory, "main_methods", [
            "no_replay_ce", "v3c_R_ce", "v3c_R_opsd", "v3c_P_opsd",
            "sdft_reference_ema_adapter_forward_kl", "inscl_reference_local_tags_matched_memory",
        ], rows),
        groups_plot(directory, "factorial_ablation", ["v3c_R_ce", "v3c_P_ce", "v3c_R_opsd", "v3c_P_opsd"], rows),
        groups_plot(directory, "replay_pools", [
            "v3c_R_opsd", "dual_replay_related_only_ce_opsd", "dual_replay_degraded_only_ce_opsd", "v3c_P_opsd",
        ], rows),
        groups_plot(directory, "all_metrics_first_panel", list(METHOD_NAMES), rows, METRICS[:7]),
        groups_plot(directory, "all_metrics_second_panel", list(METHOD_NAMES), rows, METRICS[7:]),
        trajectories(directory, curves), rate_plot(directory, {key: row for key, row in by_group.items()
                              if row["training_protocol_id"] == "v31_fixed56"}),
        seed_sensitivity(directory, per_seed), perturbation(directory, by_group, costs),
    ]
    manifest = {
        "figures": [x for x in figures if x],
        "input_tables": ["aggregate/mean_std_3seed.json", "aggregate/per_seed.json", "aggregate/costs.json",
                         "runs/<run_id>/numeric.json"],
        "source": "scripts/plot_v31_results.py",
    }
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=ROOT / "results/v3_1")
    print(json.dumps(plot(parser.parse_args().results_root), indent=2))


def plot_v3c_reproduction(root):
    directory = root / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    rows = json.loads((root / "mean_std_3seed.json").read_text())
    per_seed = json.loads((root / "per_seed.json").read_text())
    comparisons = json.loads((root / "original_vs_reproduced.json").read_text())
    effects = json.loads((root / "paired_effects.json").read_text())
    protocols = sorted({r["training_protocol_id"] for r in rows if r["status"] == "complete"})
    methods = [f"v3c_{selector}_{objective}" for selector in "RUP" for objective in ("ce", "opsd")]
    figures = []
    if protocols:
        selected = [r for r in rows if r["training_protocol_id"] == protocols[-1]]
        figures.extend([
            groups_plot(directory, "component_ablation", [m for m in methods if "_U_" not in m], selected),
            groups_plot(directory, "factorial_accuracy_and_forgetting", methods, selected, METRICS[:4]),
            groups_plot(directory, "historical_learning_and_bwt", methods, selected, METRICS[-3:]),
            groups_plot(directory, "metrics_first_panel", methods, selected, METRICS[:7]),
            groups_plot(directory, "metrics_second_panel", methods, selected, METRICS[7:]),
        ])
    observed = [row for row in comparisons if row["measured_seen_avg_score"] is not None]
    if observed:
        fig, axes = plt.subplots(1, 2, figsize=(9, 4))
        for ax, metric in zip(axes, ("seen_avg_score", "forgetting")):
            x = [r["old_" + metric] for r in observed]
            y = [r["measured_" + metric] for r in observed]
            ax.scatter(x, y, alpha=.8)
            low, high = min(x + y), max(x + y)
            ax.plot([low, high], [low, high], color="gray", linestyle=":")
            ax.set(xlabel="Original displayed value", ylabel="Measured full precision",
                   title=NAMES[metric])
        figures.append(save(fig, directory, "original_vs_reproduction"))
    measured = [(r, root / "runs" / r["actual_run_id"] / "numeric.json") for r in per_seed
                if r["actual_run_id"] and r["seed"] == MAIN_SEEDS[0]
                and r["method_id"] in {"v3c_R_opsd", "v3c_P_opsd"}]
    measured = [(r, f) for r, f in measured if f.is_file()]
    figures.append(trajectories(directory, measured))
    pairs = [r for r in effects if r["status"] == "complete" and r["contrast"] in {
        "pgdr_minus_random_ce", "pgdr_minus_random_opsd", "pgdr_minus_compat_ce",
        "pgdr_minus_compat_opsd", "factorial_interaction", "R_opsd_effect", "P_opsd_effect", "U_opsd_effect",
    }]
    if pairs:
        keys = list(dict.fromkeys(r["contrast"] for r in pairs))
        fig, axes = plt.subplots(1, 2, figsize=(11, max(4, len(keys)*.55)), sharey=True)
        for ax, metric in zip(axes, ("seen_avg_score", "bwt")):
            for stream, label, shift in zip(STREAMS, STREAM_LABELS, (-.12, .12)):
                selected = [r for r in pairs if r["stream"] == stream]
                ax.scatter([r[metric] for r in selected],
                           [keys.index(r["contrast"]) + shift for r in selected], label=label)
            ax.axvline(0, color="gray", linestyle=":")
            ax.set(title=NAMES[metric], yticks=range(len(keys)), yticklabels=[k.replace("_", " ") for k in keys])
            ax.legend()
        figures.append(save(fig, directory, "paired_seed_differences"))
    manifest = {
        "figures": [f for f in figures if f],
        "input_tables": ["mean_std_3seed.json", "per_seed.json", "original_vs_reproduced.json",
                         "paired_effects.json", "runs/<actual_run_id>/numeric.json"],
        "source": "scripts/plot_v31_results.py",
    }
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
