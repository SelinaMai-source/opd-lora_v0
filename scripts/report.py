"""Regenerate the paper tables and plots from the release or completed runs."""
import argparse
import json
from pathlib import Path

from scripts.acl_frontier import render_frontier
from scripts.acl_mechanisms import render_mechanisms
from scripts.acl_metrics import _read_run, aggregate, render_report
from scripts.acl_plan import CALIBRATION
from scripts.reproduce import ROOT, catalog, load
from scripts.run_v4 import validate_v4


def collect(output):
    rows, diagnostics = {}, {}
    for rid, (cfg, ref) in catalog().items():
        group = ref["group"]
        if group == "cap3":
            continue
        folder = output / "runs" / rid
        if not folder.is_dir():
            continue
        entry = load(folder / "registration.json")
        p = cfg["v31"]
        if any(entry[k] != v for k, v in {**ref, **p}.items()):
            raise ValueError(f"Invalid registration for {rid}")
        validate_v4(entry, output)
        key = (group, p["method_id"], p["stream"], p["seed"])
        rows[key], evidence = _read_run(folder, entry, CALIBRATION.get(group, .2))
        if evidence is not None:
            diagnostics["/".join(map(str, key[1:]))] = evidence
    if not rows:
        raise ValueError("No completed primary or diagnostic runs")
    return aggregate(rows, diagnostics, 0.2)


def rebuild(released):
    rows = {}
    for group, samples in released["measurements"].items():
        for key, values in samples.items():
            method, stream, seed = key.split("/")
            rows[group, method, stream, int(seed)] = values
    report = aggregate(rows, released["mechanisms"], released["selected_lambda"])
    if report != released:
        raise ValueError("Aggregating the archived measurements changed the report")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-runs", type=Path, help="Read outputs/runs/* instead of the archived measurements")
    parser.add_argument("--output", type=Path, default=Path("build"))
    args = parser.parse_args()
    report = (collect(args.from_runs) if args.from_runs else
              rebuild(load(ROOT / "results/v4/acl_main/report.json")))
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    files = {"report.json": json.dumps(report, indent=2, allow_nan=False) + "\n",
             "report.md": render_report(report)}
    if len(report["pareto"]) == 2:
        files["frontier.svg"] = render_frontier(report)
    if len(report["mechanisms"]) == 6:
        files["mechanisms.svg"] = render_mechanisms(report)
    for name, body in files.items():
        (out / name).write_text(body, encoding="utf-8")
    print(f"Wrote {len(files)} files for {sum(report['completed'].values())} runs to {out}")


if __name__ == "__main__":
    main()
