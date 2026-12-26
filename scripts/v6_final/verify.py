"""Offline checks for public milestone snapshots. No raw prompts or weights needed."""
import argparse
from collections import defaultdict
import json
from math import isclose, fsum
from pathlib import Path
from statistics import fmean
import tempfile
import shutil

from scripts.artifacts import sha256
from scripts.v6_final import report, stats
from scripts.v6_final.report import records
from scripts.v6_final.protocol import LOCK, ROOT, registration, eval_cells, require
from scripts.v6_final.run import source_run

TRAIN = "bb63b7168752abdd2d10a83c0e5d3e3144f78a61"
DEFAULT = ROOT/"results/v6_final"


def equal(actual, expected, what):
    require(isclose(float(actual), float(expected), rel_tol=1e-10, abs_tol=1e-11), what)


def check_eval(dest, items, runs, count):
    if not count:
        return
    evaluations = records(dest/"fresh_eval_e0_e1_e2.csv")
    expected = {(r["run_id"], r["mode"]):r for r in eval_cells(items)}
    require(len(evaluations) == count == len({(r["run_id"], r["mode"]) for r in evaluations}), "evaluations")
    for mode in ("E0","E1","E2"):
        subset = [r for r in evaluations if r["mode"]==mode]
        if not subset:
            continue
        tasks = defaultdict(list)
        for row in records(dest/"fresh"/(mode+"_tasks.csv")):
            tasks[row["run_id"]].append(row)
        require(set(tasks)=={r["run_id"] for r in subset}, "extra task scores")
        classes = defaultdict(list)
        if mode=="E2":
            for r in records(dest/"fresh/E2_classes.csv"):
                classes[r["run_id"],r["task_index"]].append(r)
        for ev in subset:
            rid = ev["run_id"]
            require(all(str(v)==ev[k] for k,v in expected[rid,mode].items()), "inference identity")
            require(ev["adapter_sha256"]==runs[rid]["adapter_sha256"], "adapter changed")
            ts = tasks[rid]
            require(len(ts)==len({r["task"] for r in ts})==(36 if mode=="E2" else 38), "task coverage")
            for t in ts:
                equal(t["Acc"],int(t["correct"])/int(t["n"]), "evaluation counts")
                if mode!="E0":
                    require(int(t["limit"])==64, "decode ceiling")
                if mode=="E2" and t["kind"]=="class":
                    values = classes[rid,t["task_index"]]
                    cls = [v for v in values if int(v["support"])]
                    equal(t["n"],sum(int(v["support"]) for v in cls), "class supports")
                    equal(t["correct"],sum(int(v["correct"]) for v in cls), "class hits")
                    for v in cls:
                        equal(v["recall"],int(v["correct"])/int(v["support"]), "recall")
                        equal(v["f1"],2*int(v["correct"])/(int(v["support"])+int(v["predicted"])), "class F1")
                    equal(t["macro_f1"],fmean(float(v["f1"]) for v in cls), "F1")
                    equal(t["balanced_accuracy"],fmean(float(v["recall"]) for v in cls), "balanced accuracy")
            require(sum(int(t["n"]) for t in ts)==int(ev["n"])==(1767 if mode=="E2" else 1890), "coverage")
            equal(ev["Acc"],fmean(float(t["Acc"]) for t in ts), "macro score")
            common = [t for t in ts if t["fresh_available"]=="True"]
            require(len(common)==36, "wrong common task count")
            equal(ev["common_Acc"],fmean(float(t["Acc"]) for t in common), "common subset")
            if mode!="E2":
                equal(ev["archive_Acc"],runs[rid]["Acc"], "archived score")
            else:
                for key in ("macro_f1","balanced_accuracy"):
                    equal(ev["class_"+key],fmean(float(t[key]) for t in ts if t["kind"]=="class"),key)


def check_public(dest, meta, complete=False):
    items = registration()
    runs = {v["run_id"]:v for v in records(dest/"runs.csv")}
    expected = {r["run_id"]:r for r,_,_ in items}
    new = [v for v in runs.values() if v["origin"]=="v6-final"]
    require(len(runs)==len(new)+15 and len(new)==meta["trained"], "invalid cell count")
    require(meta["historical"]==15 and meta["training_sha"]==TRAIN, "provenance")
    if complete:
        require((len(new),meta["evaluated"],meta["queue_status"])==(51,153,"completed"),"incomplete")
    for r in new:
        ref = expected[r["run_id"]]
        require(r["git_sha"]==TRAIN and all(str(ref[k])==r[k] for k in
                ("order","method","backbone","batch","seed","config_sha256")), "unregistered run")
    costs = defaultdict(list)
    for r in records(dest/"compute_costs.csv"):
        costs[r["run_id"]].append(r)
    require(costs.keys()==runs.keys(), "invalid compute rows")
    for rid, stages in costs.items():
        require([int(r["task_index"]) for r in stages]==list(range(38)), "incomplete stage costs")
        run = runs[rid]
        require(int(run["updates"])==1059 and int(run["presentations"])==2117 and
                int(run["replay_slots"])==407 and int(run["final_predictions"])==1890, "budget")
        for k in ("train_sec","monitor_sec","eval_sec","updates","presentations",
                  "rollouts","rollout_tokens","teacher_calls","effective_js"):
            equal(run[k],fsum(float(t[k]) for t in stages),"costs "+k)
        if run["method"] in ("C","C+","U3","Temp-only","Cap-only"):
            require(all(int(run[k])==0 for k in ("rollouts","teacher_calls","effective_js","rollout_tokens")),
                    "nonzero auxiliary work")
    tv = records(dest/"tv_bound_audit.csv")
    concentration = records(dest/"concentration_diagnostics.csv")
    require(len(tv)==37*len(runs) and len(concentration)==37*(len(runs)+3), "mechanism count")
    require(sum(int(r["flips"]) for r in tv)==3515*len(runs), "missing perturbations")
    for t in tv:
        require((float(t["tv_max"])>float(t["tv_bound"])+1e-12)==bool(int(t["violations"])), "bound audit")
    for t in concentration:
        for col in ("prob","slot"):
            equal(float(t[col+"_neff"])*float(t[col+"_hhi"]),1., "effective count")
    audit = json.loads((dest/"overlap_audit.json").read_text())
    require(not any(audit["overlaps"].values()) and audit["fresh_n"]==1767 and audit["duplicates"]==0,
            "leakage")
    check_eval(dest,items,runs,meta["evaluated"])
    with tempfile.TemporaryDirectory() as folder:
        path=Path(folder)
        for n in ("runs","tasks","mechanism_runs","tv_by_mixture","fresh_eval_e0_e1_e2"):
            if (dest/(n+".csv")).is_file():
                shutil.copyfile(dest/(n+".csv"),path/(n+".csv"))
        stats.export(path)
        report.export(path,meta)
        for item in path.rglob("*"):
            if item.is_file():
                require(item.read_bytes()==(dest/item.relative_to(path)).read_bytes(), "cannot reproduce "+item.name)
    return runs


def verify(dest=DEFAULT, complete=False, assets=None):
    dest=Path(dest)
    meta=json.loads((dest/"validation.json").read_text())
    for name,h in meta["files"].items():
        require(sha256(dest/name)==h,"digest mismatch "+name)
    runs=check_public(dest,meta,complete)
    if assets is not None:
        from scripts.v6_final import fresh_eval, metrics, mechanisms
        assets=Path(assets).resolve()
        root=assets/"v6_final_runs"
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            metrics.collect(root,assets,folder)
            mechanisms.export(root,assets,folder)
            for p in folder.rglob("*.csv"):
                require(p.read_bytes()==(dest/p.relative_to(folder)).read_bytes(), "private checks "+p.name)
        if meta["evaluated"]:
            for ev in records(dest/"fresh_eval_e0_e1_e2.csv"):
                rid,mode=ev["run_id"],ev["mode"]
                fresh_eval.validate(root/"fresh"/rid/mode,source_run(assets,root,rid),
                                    ev["order"],ev["backbone"],mode,assets=assets)
    print("Verified",len(runs),"runs,",38*len(runs),"stages,",meta["evaluated"],"independent evaluations.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest",type=Path,default=DEFAULT)
    parser.add_argument("--require-complete",action="store_true")
    parser.add_argument("--assets",type=Path)
    args=parser.parse_args()
    verify(args.dest,args.require_complete,args.assets)
