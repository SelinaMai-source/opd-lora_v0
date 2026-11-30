"""Build complete replacement experiment sections and a standalone PDF/source ZIP."""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from scripts.export_v31_results import CORE_METRICS, METRICS, ROOT
from scripts.plot_v31_results import METHOD_NAMES, STREAM_LABELS, STREAMS

SHORT = dict(zip(METRICS, (
    "Acc", "TA Acc", "F", "TA F", "Token F1", "ROUGE-L", "BLEU", "LCS", "Current Acc",
    "Current TA", "TA Mean", "HistAcc", "LearnAcc", "BWT",
)))


def tex(value):
    specials = {"&": r"\&", "%": r"\%", "_": r"\_", "#": r"\#"}
    return "".join(specials.get(char, char) for char in str(value))


def method_label(method):
    if method in METHOD_NAMES:
        return METHOD_NAMES[method]
    if method.startswith("v3c_U_"):
        return "Compat-uniform + CE"
    if method.startswith("no_replay_rho00"):
        return "Shared 0% replay"
    if "_rho" in method:
        selector, rest = method.split("_rho", 1)
        rho = rest.split("_", 1)[0]
        return f"{selector.title()} {rho}%"
    return method.replace("_", " ")


def cell(row, metric):
    mu, sd = row[metric + "_mean"], row[metric + "_sd"]
    if mu is None:
        return "---"
    mean_text = "$" + format(mu, ".3f") + "$"
    sd_text = r"$\pm" + format(sd, ".3f") + "$"
    return rf"\shortstack[r]{{{mean_text}\\{sd_text}}}"


def table(rows, metrics, caption):
    fields = ["Method", "Stream", "$n$", *(SHORT[m] for m in metrics)]
    header = " & ".join(fields) + r" \\"
    layout = "@{}p{0.22\\linewidth}lc" + "r" * len(metrics) + "@{}"
    parts = [
        r"\begingroup\setlength{\tabcolsep}{3pt}",
        r"\begin{longtable}{" + layout + "}",
        r"\caption{" + caption + r"}\\",
        r"\toprule", header, r"\midrule", r"\endfirsthead",
        r"\toprule", header, r"\midrule", r"\endhead",
    ]
    for row in rows:
        values = [
            tex(method_label(row["method_id"])), STREAM_LABELS[STREAMS.index(row["stream"])],
            f"{row['n']}/{row['expected_n']}", *(cell(row, metric) for metric in metrics),
        ]
        parts.append(" & ".join(values) + r" \\")
    parts.extend((r"\bottomrule", r"\end{longtable}", r"\endgroup"))
    return "\n".join(parts) + "\n"


def write_generated(paper, results):
    generated = paper / "generated"
    generated.mkdir(exist_ok=True)
    aggregates = results / "aggregate"
    three = json.loads((aggregates / "mean_std_3seed.json").read_text())
    five = json.loads((aggregates / "seed_sensitivity_5seed.json").read_text())
    coverage = json.loads((aggregates / "coverage.json").read_text())
    current = [row for row in three if row["training_protocol_id"] == "v3c_matched_current"]
    fixed = [row for row in three if row["training_protocol_id"] == "v31_fixed56"]
    reference = [row for row in three if row["training_protocol_id"] == "v3c_reference_commit_reproduction"]
    status = "Entries are mean and sample standard deviation for complete seed sets."
    (generated / "comparison.tex").write_text(
        table(current, CORE_METRICS, f"Matched-current comparisons. {status}")
        + (table(reference, CORE_METRICS, f"Frozen-reference v3c reproduction. {status}") if reference else "")
    )
    (generated / "rates.tex").write_text(table(fixed, CORE_METRICS, f"Fixed56 rate study. {status}"))
    (generated / "five_seed.tex").write_text(table(five, CORE_METRICS, f"Five-seed sensitivity at 20\\%. {status}"))
    (generated / "metrics_a.tex").write_text(table(three, METRICS[:5], "Main results with strict and task-aware accuracy, forgetting, and Token F1."))
    (generated / "metrics_b.tex").write_text(table(three, METRICS[5:8], "Main results with response quality metrics.") +
                                             table(three, METRICS[8:11], "Main results with current-task and task-aware metrics.") +
                                             table(three, METRICS[11:], "Main results with the three added continual-learning metrics."))
    one = coverage["phase1"].get("completed", 0)
    two = coverage["phase2"].get("completed", 0)
    interpretations = [f"The validated follow-up currently includes {one} of 36 phase-one runs and {two} of 62 phase-two runs."]
    if reference:
        validated = coverage.get("corrected", {}).get("complete", 0)
        interpretations.append(
            f"The v3c panel has {validated} of 36 validated full-precision conditions. "
            "The reference reproduction carries its own training and evaluation identifiers."
        )
    pairs = json.loads((aggregates / "paired_effects_summary.json").read_text())
    for row in pairs:
        if row["status"] != "complete":
            continue
        if not row["contrast"].startswith("fixed56_rho"):
            if row["contrast"] in {"pgdr_minus_random_ce", "pgdr_minus_random_opsd", "pgdr_minus_compat_ce",
                                   "pgdr_minus_compat_opsd", "R_opsd_effect", "P_opsd_effect",
                                   "U_opsd_effect", "factorial_interaction"}:
                stream = STREAM_LABELS[STREAMS.index(row["stream"])]
                values = ", ".join(f"{SHORT[key]} {row[key + '_mean']:+.3f}" for key in CORE_METRICS)
                name = tex(row["contrast"].replace("_", " "))
                interpretations.append(f"On {stream}, {name} across three seeds gives {values}.")
            continue
        ratio = row["contrast"].split("rho", 1)[1].split("_", 1)[0]
        stream = STREAM_LABELS[STREAMS.index(row["stream"])]
        values = ", ".join(f"{SHORT[key]} {row[key + '_mean']:+.3f}" for key in CORE_METRICS)
        interpretations.append(f"For {stream} at {ratio}\\% and $n={row['n']}$, PGDR minus Random is {values}.")
    if len(interpretations) == 1:
        interpretations.append("The registered fixed56 comparisons need complete seed sets before interpreting the ratio and sensitivity effects.")
    (generated / "interpretation.tex").write_text("\n\n".join(interpretations) + "\n")
    figures = results / "figures"
    manifest = figures / "manifest.json"
    names = json.loads(manifest.read_text())["figures"] if manifest.is_file() else []
    copied = []
    for name in names:
        filename = f"{name}.pdf"
        shutil.copy2(figures / filename, paper / "sections/figures" / filename)
        copied.append(
            r"\begin{figure}[p]\centering" + "\n" +
            r"\includegraphics[width=\linewidth]{sections/figures/" + filename + "}\n" +
            r"\caption{" + tex(name.replace("_", " ").capitalize()) +
            r". Means and error bars use the indicated complete seed set.}\end{figure}" + "\n"
        )
    (generated / "figures.tex").write_text("\n".join(copied))
    inscl_summary = results.parent / "inscl_intent_json/mean_std_3seed.json"
    inscl = json.loads(inscl_summary.read_text()) if inscl_summary.is_file() else []
    (generated / "inscl_intent_json.tex").write_text(
        table(inscl, CORE_METRICS, "Structured-intent InsCL, a separately registered cohort.") if inscl else ""
    )


def export(results, destination):
    source = destination / "PGDR_OPSD_experimental_source"
    source.mkdir(parents=True, exist_ok=True)
    shutil.copytree(ROOT / "paper", source, dirs_exist_ok=True)
    (source / "sections/figures").mkdir(exist_ok=True)
    write_generated(source, results)
    command = ["pdflatex", "-halt-on-error", "-interaction=nonstopmode", "experimental_report.tex"]
    log_path = destination / "experimental_report_compile.log"
    with log_path.open("w") as log:
        for step in (command, ["bibtex", "experimental_report"], command, command):
            subprocess.run(step, cwd=source, stdout=log, stderr=subprocess.STDOUT, check=True)
    shutil.copy2(source / "experimental_report.pdf", destination / "PGDR_OPSD_experimental_update.pdf")
    zip_path = destination / "PGDR_OPSD_experimental_source.zip"
    with ZipFile(zip_path, "w", ZIP_DEFLATED) as archive:
        for file in sorted(source.rglob("*")):
            if file.is_file() and (file.suffix in {".tex", ".bib"} or "figures" in file.parts):
                archive.write(file, file.relative_to(source))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=ROOT / "results/v3_1")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export(args.results_root, args.output)
