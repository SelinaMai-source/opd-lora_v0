"""Compile the standalone v3.2 experimental manuscript and replacement sections."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
from zipfile import ZipFile, ZIP_DEFLATED

from scripts.export_v31_results import CORE_METRICS, METRICS
from scripts.export_v31_paper import table
from scripts.export_v32_results import json_rows
from scripts.plot_v31_results import STREAM_LABELS, STREAMS
from scripts.v31_matrix import ROOT


PDF = "PGDR_OPSD_v3_2_experimental_update.pdf"
SOURCE_ZIP = "PGDR_OPSD_v3_2_LaTeX.zip"

SETUP_ADDENDUM = r"""

\paragraph{v3.2 matched controls.}
At the Fixed56 20\% budget, Random (R), compatibility-filtered uniform (U),
and prototype-ranked PGDR (P) all use CE+OPSD, start with 45 fit presentations,
and then use 45 fit and 11 replay presentations per stage. U keeps PGDR's
Degraded selection, compatibility filter and refill rules, and samples the
Related slot uniformly among compatible tasks. The three-seed panel uses
456, 789 and 42. The five-seed panel adds 2024 and 2025.
The matched-current component and replacement studies use the three-seed
panel and share a separate, unperturbed matched-current full-method control.
The frozen v3c factorial study uses its reference scorer and training identity.
Per-run accounting sums optimizer updates, training time and evaluation time
over stages and records the maximum stage peak GPU allocation.

\paragraph{Additional metrics.}
The task-aware seen-average accuracy and forgetting use the task-aware matrix
in place of the strict accuracy matrix. Token F1, ROUGE-L, BLEU, LCS overlap
and task-aware score mean summarize the final seen-stage response metrics.
Current accuracy and current task-aware accuracy are the last task's strict
and task-aware accuracy at the final stage. The accompanying full-precision
tables retain all 14 metrics for each complete run.
"""

CONTRASTS = (
    ("fixed56_P_minus_R", 5, "Fixed56 PGDR minus Random"),
    ("fixed56_P_minus_U", 5, "Fixed56 PGDR minus compatibility-filtered uniform"),
    ("v3c_factorial_interaction", 3, "Frozen v3c PGDR-by-OPSD interaction"),
    ("component_full_minus_related", 3, "Matched-current full minus Related-only"),
    ("component_full_minus_degraded", 3, "Matched-current full minus Degraded-only"),
    ("replacement25_minus_0", 3, r"Matched-current 25\% replacement minus zero"),
    ("replacement50_minus_0", 3, r"Matched-current 50\% replacement minus zero"),
)


def conclusion(root):
    rows = json_rows(root / "aggregate/paired_effects_summary.json")
    complete = {(row["contrast"], row["n"], row["stream"]): row
                for row in rows if row["status"] == "complete"}
    paragraphs = [
        r"\section{Conclusion}",
        "The matched comparisons estimate how replay selection affects learning and "
        "retention on each stream. The paired differences below use complete seed "
        "cohorts. Each value is a difference in score units.",
    ]
    for contrast, seeds, label in CONTRASTS:
        for stream, stream_label in zip(STREAMS, STREAM_LABELS):
            row = complete.get((contrast, seeds, stream))
            if row is None:
                continue
            accuracy = row["seen_avg_score_mean"]
            forgetting = row["forgetting_mean"]
            paragraphs.append(
                f"{label} on {stream_label} ($n={seeds}$) gives a mean accuracy "
                f"difference of ${accuracy:+.4f}$ and a mean forgetting difference "
                f"of ${forgetting:+.4f}$."
            )
    paragraphs.append(
        "The paired cohorts are small and the estimates are descriptive. The two "
        "task orders and the frozen backbone delimit the population studied."
    )
    return "\n\n".join(paragraphs) + "\n"


def export(root, output, public=None):
    paper=output/"source"
    sections=paper/"sections"
    figures=sections/"figures"
    figures.mkdir(parents=True,exist_ok=True)
    shutil.copy2(ROOT/"paper/custom.bib",paper/"custom.bib")
    setup = (ROOT / "paper/sections/04_experimental_setup.tex").read_text()
    (sections / "04_experimental_setup.tex").write_text(setup + SETUP_ADDENDUM)
    tables=root/"tables"
    experiment=(
        "\\section{Final Controlled Experiments}\n"
        "We compare Random replay, compatibility-filtered uniform replay, and prototype-ranked replay at the same "
        "Fixed56 budget. The full matched-current control follows the allocation of the fixed perturbation arm "
        "and provides a common point of comparison for the replay-pool controls.\n"
    )
    for question, studies in (
        ("RQ1. Matched-budget effectiveness", (
            ("main_comparison_3seed", "Fixed56 replay at 20 percent across three training seeds."),
        )),
        ("RQ2. Prototype ranking and compatibility", (
            ("fixed56_comparison_5seed", "Fixed56 replay at 20 percent across five training seeds."),
        )),
        ("RQ3. OPSD and replay selection", (
            ("factorial_ablation", "Replay selection crossed with objective in the frozen v3c reproduction."),
        )),
        ("RQ4. Related and Degraded replay", (
            ("dual_replay_ablation", "Matched-current replay components."),
        )),
        ("RQ5. Replay budget and replacement", (
            ("replay_rate_sensitivity", "Fixed56 replay-rate sensitivity across three training seeds."),
            ("replay_perturbation", "Matched-current replay replacement."),
        )),
        ("RQ6. Reference baselines, cost and limitations", (
            ("baseline_validation", "Separately registered InsCL and SDFT benchmark adaptations."),
        )),
    ):
        experiment += rf"\subsection{{{question}}}" + "\n"
        for name, caption in studies:
            experiment += table(json_rows(tables / (name + ".json")), CORE_METRICS, caption)
    costs = json_rows(tables / "computational_cost.json")
    if costs:
        peak_gib = max(row["peak_gpu_bytes"] for row in costs) / 2**30
        training_hours = sum(row["training_seconds"] for row in costs) / 3600
        evaluation_hours = sum(row["evaluation_seconds"] for row in costs) / 3600
        experiment += (
            f"Across {len(costs)} v3.2 controls, recorded training and evaluation "
            f"times sum to {training_hours:.2f} and {evaluation_hours:.2f} GPU-hours, "
            f"respectively. The largest recorded GPU allocation was {peak_gib:.2f} GiB. "
            "Per-run costs appear in the accompanying public computational-cost table.\n"
        )
    experiment += (
        "The SDFT adaptation uses a LoRA EMA teacher and short benchmark completions. "
        "Its diagnostics track fit and monitor behavior separately from official scores. "
        "The first-stage reproduction audit matches initial state and training order and "
        "records update-level disagreement. The trace cannot attribute disagreement "
        "to a particular GPU operation.\n"
    )
    (sections/"05_experiments.tex").write_text(experiment)
    (sections / "06_conclusion.tex").write_text(conclusion(root))
    methods=json_rows(tables/"main_comparison_3seed.json")
    appendix = r"""\section{Baseline protocols and complete metrics}
\label{sec:followup-appendix}

The six structured-intent InsCL runs use the frozen local Llama tagger,
JSON-constrained decoding, cosine-ground-cost transport and a matched memory
quota. The legacy tagging attempts remain separate reference records.
SDFT uses a demonstration-conditioned forward KL objective with a 0.99
EMA of the student LoRA weights. The full scoring and time records for each
protocol accompany the public result tables.
"""
    for i in (0,5,10):
        appendix+=table(methods,METRICS[i:i+5],"Fixed56 three-seed results. Means and sample standard deviations.")
    figure_names = json_rows(root / "figures/manifest.json").get("figures", [])
    for name in figure_names:
        shutil.copy2(root/"figures"/(name+".pdf"),figures/(name+".pdf"))
        appendix+=rf"""\begin{{figure}}[p]\centering
\includegraphics[width=\linewidth]{{sections/figures/{name}.pdf}}
\caption{{{name.replace("_"," ").capitalize()}.}}
\end{{figure}}
"""
    (sections/"appendix.tex").write_text(appendix)
    (paper/"experimental_report.tex").write_text(r"""\documentclass{article}
\usepackage[margin=1in]{geometry}
\usepackage{graphicx,booktabs,longtable}
\title{PGDR--OPSD Final Controlled Experiments (v3.2)}
\author{}
\begin{document}
\maketitle
\input{sections/04_experimental_setup}
\input{sections/05_experiments}
\input{sections/06_conclusion}
\appendix
\input{sections/appendix}
\bibliographystyle{plain}
\bibliography{custom}
\end{document}
""")
    log=output/"compile.log"
    cmd=["pdflatex","-halt-on-error","-interaction=nonstopmode","experimental_report.tex"]
    with log.open("w") as logs:
        for step in (cmd,["bibtex","experimental_report"],cmd,cmd):
            subprocess.run(step,cwd=paper,stdout=logs,stderr=subprocess.STDOUT,check=True)
    shutil.copy2(paper / "experimental_report.pdf", output / PDF)
    sources = [paper / "experimental_report.tex", paper / "custom.bib",
               sections / "04_experimental_setup.tex", sections / "05_experiments.tex",
               sections / "06_conclusion.tex", sections / "appendix.tex",
               *(figures / (name + ".pdf") for name in figure_names)]
    with ZipFile(output / SOURCE_ZIP, "w", ZIP_DEFLATED) as bundle:
        for file in sources:
            bundle.write(file, file.relative_to(paper))
    if public is not None:
        public.mkdir(parents=True, exist_ok=True)
        for name in (PDF, SOURCE_ZIP):
            shutil.copy2(output / name, public / name)
        compiled = log.read_text().replace(str(output.resolve()), ".").replace(str(ROOT), ".")
        (public / log.name).write_text(compiled)
        for file in sources:
            destination = public / "source" / file.relative_to(paper)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(file, destination)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_root",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--public", type=Path, help="Copy the release files to this directory")
    args=parser.parse_args()
    export(args.results_root, args.output, public=args.public)
