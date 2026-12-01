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
from scripts.v31_matrix import ROOT


def export(root, output):
    paper=output/"source"
    sections=paper/"sections"
    figures=sections/"figures"
    figures.mkdir(parents=True,exist_ok=True)
    shutil.copy2(ROOT/"paper/custom.bib",paper/"custom.bib")
    shutil.copy2(ROOT/"paper/sections/04_experimental_setup.tex",sections/"04_experimental_setup.tex")
    tables=root/"tables"
    experiment=(
        "\\section{Final Controlled Experiments}\n"
        "We compare Random replay, compatibility-filtered uniform replay, and prototype-ranked replay at the same "
        "Fixed56 budget. The full matched-current control follows the allocation of the fixed perturbation arm "
        "and provides a common point of comparison for the replay-pool controls.\n"
    )
    for name, caption in (
        ("main_comparison_3seed","Fixed56 replay at 20 percent across three training seeds."),
        ("fixed56_comparison_5seed","Fixed56 replay at 20 percent across five training seeds."),
        ("dual_replay_ablation","Matched-current replay components."),
        ("replay_perturbation","Matched-current replay replacement."),
    ):
        experiment+=table(json_rows(tables/(name+".json")),CORE_METRICS,caption)
    (sections/"05_experiments.tex").write_text(experiment)
    methods=json_rows(tables/"main_comparison_3seed.json")
    appendix="\\section{Full-precision evidence and all metrics}\n"
    for i in (0,5,10):
        appendix+=table(methods,METRICS[i:i+5],"Fixed56 three-seed results. Means and sample standard deviations.")
    for name in json_rows(root/"figures/manifest.json").get("figures",[]):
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
\title{PGDR--OPSD Final Controlled Experiments}
\author{}
\begin{document}
\maketitle
\input{sections/04_experimental_setup}
\input{sections/05_experiments}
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
    shutil.copy2(paper/"experimental_report.pdf",output/"PGDR_OPSD_v3_2_experimental_update.pdf")
    with ZipFile(output/"PGDR_OPSD_v3_2_LaTeX.zip","w",ZIP_DEFLATED) as bundle:
        for file in sorted(paper.rglob("*")):
            if file.is_file() and file.suffix in {".tex",".bib",".pdf"} and file.name!="experimental_report.pdf":
                bundle.write(file,file.relative_to(paper))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_root",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    export(args.results_root,args.output)
