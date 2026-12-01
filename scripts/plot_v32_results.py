"""Make v3.2 figures from validated cohort tables and measured replay records."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

from scripts.export_v31_results import CORE_METRICS, METRICS, NAMES
from scripts.export_v32_results import RHO20, COMPONENT, REPLACEMENT, FACTORIAL, RATE, json_rows
from scripts.plot_v31_results import groups_plot, plt, save, STREAMS, STREAM_LABELS
from scripts.v3c_repro_instrument import atomic_json
from scripts.v31_matrix import FIXED_PROTOCOL
from scripts.v32_matrix import FIXED_U


def scatter(figures, name, records, x, y, xlabel, ylabel):
    if not records:
        return None
    fig, axes = plt.subplots(1,2,figsize=(9,3.8),sharey=True)
    for ax, stream, title in zip(axes,STREAMS,STREAM_LABELS):
        by_method=defaultdict(list)
        for row in records:
            if row["stream"] == stream:
                a,b=x(row),y(row)
                if a is not None and b is not None:
                    by_method[row["method_id"]].append((a,b))
        for method, pairs in by_method.items():
            ax.scatter(*(list(v) for v in zip(*pairs)),s=22,alpha=.7,label=method)
        ax.set(xlabel=xlabel,title=title)
        if by_method:
            ax.legend(fontsize=6)
    axes[0].set_ylabel(ylabel)
    fig.tight_layout()
    return save(fig,figures,name)


def plot(root):
    tables=root/"tables"
    figures=root/"figures"
    figures.mkdir(parents=True,exist_ok=True)
    collection=json_rows(root/"aggregate/mean_std_3seed.json")
    combine=[]
    for name, table_name, methods, metrics in (
        ("fixed56_random_uniform_pgdr_3seed","main_comparison_3seed",RHO20,CORE_METRICS),
        ("fixed56_random_uniform_pgdr_5seed","fixed56_comparison_5seed",RHO20,CORE_METRICS),
        ("dual_replay_component_ablation","dual_replay_ablation",COMPONENT,CORE_METRICS),
        ("replay_replacement_robustness","replay_perturbation",REPLACEMENT,CORE_METRICS),
        ("replay_rate_sensitivity","replay_rate_sensitivity",RATE,CORE_METRICS),
        ("all_metrics_panel_1","main_comparison_3seed",RHO20,METRICS[:7]),
        ("all_metrics_panel_2","main_comparison_3seed",RHO20,METRICS[7:]),
    ):
        data=json_rows(tables/(table_name+".json"))
        identities={(r["training_protocol_id"],r["evaluation_protocol_id"],r["expected_n"]) for r in data}
        if len(identities)>1:
            raise ValueError(f"Mixed plot protocols or seed cohorts for {name}")
        combine.append(groups_plot(figures,name,methods,data,metrics))
    rows=[r for r in json_rows(root/"aggregate/per_seed.json") if r["metrics_status"]=="complete"]
    main=[r for r in rows if r["method_id"] in RHO20 and r["training_protocol_id"]==FIXED_PROTOCOL]
    combine.append(scatter(figures,"stability_plasticity_tradeoff",main,lambda r:r["learning_accuracy"],
                           lambda r:r["historical_accuracy"],"Learning accuracy","Historical accuracy"))
    paired=[dict(r,method_id=r["contrast"]) for r in json_rows(root/"aggregate/paired_effects.json")
            if r["status"]=="complete"]
    for fig_name, filt in (("prototype_paired_seed_effects",lambda r:r["contrast"]=="fixed56_P_minus_U"),
                           ("factorial_interaction",lambda r:r["contrast"]=="v3c_factorial_interaction")):
        combine.append(scatter(figures,fig_name, [r for r in paired if filt(r)],lambda r:r["seed"],
                               lambda r:r["seen_avg_score"],"Paired training seed","Accuracy difference"))
    mechanism=[r for r in json_rows(tables/"prototype_mechanism.json") if r["method_id"] in RHO20 and r["stage"]]
    for name, field, y in (("replay_task_coverage","distinct_tasks","Distinct historical tasks"),
                            ("replay_concentration","concentration","Largest task share")):
        combine.append(scatter(figures,name,mechanism,lambda r:r["stage"]+1,lambda r:r[field],"Training stage",y))
    grouped=defaultdict(list)
    for row in mechanism:
        grouped[row["run_id"]].extend(row["selected_cosines"] or [])
    combine.append(scatter(figures,"prototype_similarity_vs_retention",[r for r in main if grouped[r["run_id"]]],
                           lambda r:mean(grouped[r["run_id"]]),lambda r:r["historical_accuracy"],
                           "Mean realized replay cosine","Historical accuracy"))
    traces=[]
    for row in main:
        if row["seed"]!=456:
            continue
        trial=root/"runs"/row["run_id"]/"numeric.json"
        if not trial.is_file():
            trial=Path(__file__).resolve().parents[1]/"results/v3_1/runs"/row["run_id"]/"numeric.json"
        if trial.is_file():
            data=json_rows(trial)
            traces.extend({"stream":row["stream"],"method_id":row["method_id"],**stage} for stage in data["stages"])
    combine.append(scatter(figures,"learning_and_retention_trajectories",traces,lambda r:r["stage"]+1,
                           lambda r:r["historical_accuracy"],"Stage","Historical accuracy"))
    manifest={"figures":[x for x in combine if x],"source":"scripts/plot_v32_results.py",
              "numeric_sources":["aggregate/","tables/","runs/"]}
    atomic_json(figures/"manifest.json",manifest)
    return manifest


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_root",type=Path)
    print(plot(parser.parse_args().results_root))
