"""Order- and seed-paired analyses of verified controlled_v6 outcomes.

All outputs can be rebuilt offline from runs.csv, tasks.csv and the locked
matrices. Unavailable observations remain missing, including during training.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path
from statistics import mean, stdev
from typing import NamedTuple

from scripts.v6.report import SEEDS, _csv, check, close


CONFIG = Path(__file__).resolve().parents[2]/"configs"
CORE = ("C+", "D+", "U3", "D", "C")
HISTORICAL = ("S", "M", "M+")
COMPONENTS = ("Temp-only", "Cap-only")
TAILS = (1, 3, 4, 5, 10)
FORGET = ("PositiveForgetting_pp", *(f"Tail{k}_pp" for k in TAILS))
STRICT = ("Acc_pp", "Hist_pp", "Learn_pp", "BWT_pp", *FORGET)
QUALITY = (*STRICT, "Token_F1_pp", "ROUGE_L_pp")
COST = ("rollouts", "rollout_tokens", "teacher_calls", "effective_js", "train_sec",
        "monitor_sec", "eval_sec", "wall_seconds", "peak_vram")
METRICS = (*QUALITY, *COST)
GRID = (("llama", "B"), ("llama", "C"), ("llama", "D"), ("qwen", "B"))
POOLS = (("llama", "CD"), ("llama", "BCD"))
EFFECTS = {
    "Delta_sampling": "C+-C",
    "Delta_sampling_OPSD": "D+-D",
    "Delta_OPSD": "D+-C+",
    "Delta_OPSD_base": "D-C",
    "Interaction": "Interaction",
    "Cplus_minus_U3": "C+-U3",
}


def _read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _write(dest, name, records, fields=None):
    table = [{k: float(v) if isinstance(v, Fraction) else v for k, v in r.items()} for r in records]
    _csv(dest/(name+".csv"), table, fields)
    return len(table)


def _registration():
    meta = {}
    for r in _read(CONFIG/"v6/phase1_matrix.csv"):
        meta[r["run_id"]] = dict(backbone="llama", order="B", method=r["code"].replace("plus", "+"),
                                 seed=int(r["seed"]), batch=0, origin="v6", config_sha256=r["config_sha256"])
    for r in _read(CONFIG/"v6_final/experiment_matrix.csv"):
        meta[r["run_id"]] = dict(backbone=r["backbone"], order=r["order"], method=r["method"],
                                 seed=int(r["seed"]), batch=int(r["batch"]), origin="v6-final",
                                 config_sha256=r["config_sha256"])
    keys = {(r["backbone"], r["order"], r["method"], r["seed"]) for r in meta.values()}
    expected = {(b, o, m, s) for b, o in GRID for m in _methods(b, o) for s in SEEDS}
    check(len(meta) == 66 and keys == expected, "invalid registered cells")
    return meta


def _methods(backbone, order):
    if backbone == "qwen":
        return ("C+", "C")
    return (*CORE, *COMPONENTS, *HISTORICAL) if order == "B" else CORE


def strict_scores(tasks, omit=None):
    """Input tuples hold canonical task, original chronological index and strict fractions."""
    kept = [(i, learned, final) for task, i, learned, final in tasks if task != omit]
    hist = [(a, b) for i, a, b in kept if i < 37]
    check(len(kept) == (38 if omit is None else 37) and len(hist) in (36, 37), "missing task")
    drops = sorted((100*max(0, a-b) for a, b in hist), reverse=True)
    return dict(Acc_pp=100*mean(b for _, _, b in kept), Hist_pp=100*mean(b for _, b in hist),
                Learn_pp=100*mean(a for _, a, _ in kept), BWT_pp=100*mean(b-a for a, b in hist),
                PositiveForgetting_pp=mean(drops),
                **{f"Tail{k}_pp": mean(drops[:k]) for k in TAILS})


def _load(dest):
    registered = _registration()
    manifest = json.loads((CONFIG/"v6_final/order_manifest.json").read_text())["orders"]
    names = {r["original_segment_id"]: r["task"] for r in manifest["B"]["tasks"]}
    check(set(names) == set(range(38)) and len({name.split("_")[0] for name in names.values()}) == 38,
          "canonical task mismatch")
    panel, by_cell, tail = {}, {}, []
    raw = defaultdict(list)
    for r in _read(dest/"tasks.csv"):
        raw[r["run_id"]].append(r)
    for r in _read(dest/"runs.csv"):
        rid = r["run_id"]
        meta = registered[rid]
        check(all(r[k] == str(v) for k, v in meta.items()), "run identity drift "+rid)
        cell = meta["backbone"], meta["order"], meta["method"], meta["seed"]
        check(cell not in panel, "duplicate cell "+rid)
        rows = sorted(raw.pop(rid, []), key=lambda x: int(x["task_index"]))
        expected = manifest[meta["order"]]["tasks"]
        records = []
        for i, (task, spec) in enumerate(zip(rows, expected, strict=True)):
            n = int(task["n_eval"])
            d, a = int(task["diagonal_strict_correct"]), int(task["final_strict_correct"])
            check(all(task[k] == str(v) for k, v in meta.items() if k != "config_sha256")
                  and int(task["task_index"]) == i and task["task"] == names[spec["original_segment_id"]] == spec["task"]
                  and n == spec["n_eval"] and 0 <= d <= n and 0 <= a <= n and (i < 37 or d == a),
                  "invalid task record "+rid)
            close(float(task["Acc"]), a/n, "final count "+rid)
            close(float(task["Learn"]), d/n, "diagonal count "+rid)
            records.append((task["task"], i, Fraction(d, n), Fraction(a, n)))
        scores = strict_scores(records)
        for k in ("Acc", "Learn", "Hist", "BWT"):
            close(scores[k+"_pp"], 100*float(r[k]), rid+" "+k)
        for k in ("PositiveForgetting_pp", "Tail4_pp"):
            close(scores[k], float(r[k]), rid+" "+k)
        tail.append(dict(run_id=rid, **{k: meta[k] for k in ("backbone", "order", "method", "seed")}, **scores))
        scores.update({k+"_pp": 100*Fraction(r[k]) for k in ("Token_F1", "ROUGE_L")})
        scores.update({k: Fraction(r[k]) for k in COST})
        check(all(0 <= scores[k] <= 100 for k in ("Token_F1_pp", "ROUGE_L_pp"))
              and all(scores[k] >= 0 for k in COST) and scores["monitor_sec"] <= scores["train_sec"]
              and all(scores[k].denominator == 1 for k in COST[:4]), "invalid cost or score "+rid)
        by_cell[cell], panel[cell] = records, scores
    check(not raw, "orphan task records")
    coverage = [dict(run_id=rid, **meta, complete=int((meta["backbone"], meta["order"], meta["method"],
                meta["seed"]) in panel)) for rid, meta in registered.items()]
    return panel, by_cell, tail, coverage, [names[i] for i in range(38)]


class Group(NamedTuple):
    backbone: str
    order: str
    kind: str
    name: str
    terms: tuple

    def label(self):
        return dict(backbone=self.backbone, order=self.order, kind=self.kind, name=self.name)

    def outcome(self, panel, seed, orders=None):
        """Within each seed require every arm and every order in the target set."""
        orders = self.order if orders is None else orders
        observations = []
        for order in orders:
            for method, sign in self.terms:
                values = panel.get((self.backbone, order, method, seed))
                if values is None:
                    return None
                observations.append((values, sign))
        if len(observations) == 1:
            return observations[0][0]
        return {k: sum(r[k]*sign for r, sign in observations)/len(orders) for k in observations[0][0]}


def groups(backbone, order):
    methods = _methods(backbone, order)
    for m in methods:
        yield Group(backbone, order, "method", m, ((m, 1),))
    for left, right in combinations(methods, 2):
        if (left == "C+" and right in ("D+", *COMPONENTS)) or (left == "C" and right in COMPONENTS):
            left, right = right, left
        yield Group(backbone, order, "contrast", left+"-"+right, ((left, 1), (right, -1)))
    if backbone == "llama":
        yield Group(backbone, order, "contrast", "Interaction", (("D+", 1), ("C+", -1), ("D", -1), ("C", 1)))


def _paired(panel):
    pairs, matrix = [], []
    for backbone, order in GRID:
        for seed in SEEDS:
            contrasts = {}
            for g in groups(backbone, order):
                if g.kind == "method":
                    continue
                effect = g.outcome(panel, seed)
                contrasts[g.name] = effect or {}
                if len(g.terms) == 2:
                    pairs.append(dict(backbone=backbone, order=order, contrast=g.name,
                                      left=g.terms[0][0], right=g.terms[1][0], seed=seed,
                                      complete=int(effect is not None),
                                      **{k: contrasts[g.name].get(k) for k in METRICS}))
            if backbone == "llama":
                for metric in METRICS:
                    inputs = {m.replace("+", "plus"): panel.get((backbone, order, m, seed), {}).get(metric)
                              for m in ("C", "C+", "D", "D+", "U3")}
                    effects = {name: contrasts[key].get(metric) for name, key in EFFECTS.items()}
                    matrix.append(dict(backbone=backbone, order=order, seed=seed, metric=metric,
                                       **inputs, **effects))
    return pairs, matrix


def _summary(g, sampled):
    for k in METRICS:
        values = [row[k] for row in sampled if row is not None]
        wins = losses = ties = None
        if values and g.kind == "contrast" and g.name != "Interaction" and k in QUALITY:
            sign = -1 if k in FORGET else 1
            wins = sum(sign*v > 0 for v in values)
            losses = sum(sign*v < 0 for v in values)
            ties = len(values)-wins-losses
        yield dict(**g.label(), n=len(values), expected=len(SEEDS), metric=k,
                   mean=mean(values) if values else None,
                   sd=stdev(values) if len(values) > 1 else None, wins=wins, ties=ties, losses=losses)


def _omit(g, axis, omitted, sampled, fields):
    valid = [r for r in sampled if r is not None]
    return dict(**g.label(), axis=axis, omitted=omitted, n=len(valid), expected=len(sampled),
                **{k: mean(r[k] for r in valid) if valid else None for k in fields})


def _sensitivity(panel, all_groups):
    summary, omitted, pooled, worst = [], [], [], []
    for g in all_groups:
        values = {s: g.outcome(panel, s) for s in SEEDS}
        summary.extend(_summary(g, values.values()))
        for seed in SEEDS:
            kept = [r for s, r in values.items() if s != seed]
            omitted.append(_omit(g, "seed", seed, kept, METRICS))
        if len(g.order) == 1:
            continue
        for seed, effect in values.items():
            pooled.append(dict(**g.label(), seed=seed, complete=int(effect is not None),
                               **{k: (effect or {}).get(k) for k in METRICS}))
        means = {}
        for order in g.order:
            kept = [g.outcome(panel, s, g.order.replace(order, "")) for s in SEEDS]
            omitted.append(_omit(g, "order", order, kept, METRICS))
            by_seed = [g.outcome(panel, s, order) for s in SEEDS]
            if all(by_seed):
                means[order] = {k: mean(r[k] for r in by_seed) for k in QUALITY}
        for k in QUALITY:
            extreme, names = None, ""
            if len(means) == len(g.order):
                extreme = (max if k in FORGET else min)(v[k] for v in means.values())
                names = "|".join(o for o, v in means.items() if v[k] == extreme)
            worst.append(dict(**g.label(), metric=k, complete_orders=len(means), expected_orders=len(g.order),
                              worst_order=names, worst_mean=extreme))
    return summary, omitted, pooled, worst


def export(dest: Path):
    """Write registered contrasts and sensitivity tables alongside the input exports."""
    dest = Path(dest)
    panel, records, tail, coverage, tasks = _load(dest)
    pairs, matrix = _paired(panel)
    all_groups = [g for key in (*GRID, *POOLS) for g in groups(*key)]
    summary, omitted, pooled, worst = _sensitivity(panel, all_groups)
    tables = {"coverage": coverage, "paired_comparisons": pairs, "interaction_2x2": matrix,
              "summary": summary, "leave_one_out": omitted, "order_averaged_seeds": pooled,
              "worst_order": worst}
    # Omit the identical canonical task across every order, preserving original
    # stage roles. Dropping the last task leaves all 37 historical tasks intact.
    for task in tasks:
        reduced = {cell: strict_scores(rows, task) for cell, rows in records.items()}
        for g in all_groups:
            values = [g.outcome(reduced, s) for s in SEEDS]
            row = _omit(g, "task", task.split("_")[0], values, STRICT)
            tables.setdefault("leave_one_task_"+g.order, []).append(row)
    counts = {name: _write(dest, name, records) for name, records in tables.items()}
    counts["tail_sensitivity"] = _write(dest, "tail_sensitivity", tail,
                                      ["run_id", "backbone", "order", "method", "seed", *STRICT])
    return counts


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dest", type=Path, help="Directory containing runs.csv and tasks.csv")
    print(export(cli.parse_args().dest))
