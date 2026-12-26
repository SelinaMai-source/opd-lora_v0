"""Offline monitor interventions and source concentration on accepted runs.

    python -B -m scripts.v6_final.mechanisms PRIVATE_OUTPUT ASSETS EXPORT

Run metrics.collect first. No training or generation is invoked here.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from itertools import groupby
from math import ceil, exp, fsum, tanh
from pathlib import Path
from random import Random
from statistics import correlation, fmean, stdev

from methods.v31_replay import identity_hash
from scripts.artifacts import sha256
from scripts.v6.report import SEEDS, _csv, _predictions, check, close, read, signature


TAG = ("run_id", "origin", "backbone", "order", "method", "seed")
EXPOSURES = ("prob_hhi", "slot_hhi", "prob_neff", "slot_neff")
OUTCOMES = ("Acc", "BWT", "Tail4_pp")
V7_SHA = "01ee8bbf79edeee4c318f42dbf2cf9e23809545f"
TOL = 1e-12


def _csv_rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _probabilities(ids, drops, compat, tau, uniform):
    """Replicate v6 floating-point evaluation order, including restricted pools."""
    if uniform:
        return [1./len(ids)] * len(ids)
    peak = max(drops[i] for i in ids)
    weights = [exp((drops[i]-peak)/tau) for i in ids]
    total = sum(weights)
    k = sum(i in compat for i in ids)
    a = .75 if k else 1.
    return [a*w/total + (.25/k if i in compat else 0.) for i, w in zip(ids, weights)]


def _weak_rank(p):
    """Encode ordered tie groups. Ignore binary64 noise at nominal ties."""
    out, pivot = [], None
    for i in sorted(range(len(p)), key=p.__getitem__, reverse=True):
        if pivot is None or pivot-p[i] > TOL:
            pivot = p[i]
            out.append(0)
        out[-1] |= 1 << i
    return tuple(out)


def _flips(prev, compatible, tau, uniform=False):
    """Return one TV value per binary flip, and the changed weak-order count."""
    ids = range(len(prev))
    hits = [round(5*r["accuracy"]) for r in prev]
    drops = [r["forgetting"] for r in prev]
    p = _probabilities(ids, drops, compatible, tau, uniform)
    ranks = _weak_rank(p)
    values, changes = [], 0
    for j, row in enumerate(prev):
        close(hits[j]/5, row["accuracy"], "non-binary monitor")
        check(row["segment_id"] == j and 0 <= hits[j] <= 5, "invalid observation")
        first = j == len(prev)-1
        best = row["best_historical_accuracy"]
        close(drops[j], 0. if first else max(0., best-hits[j]/5), "inconsistent degradation")
        # One flip per observed probe. All correct-to-wrong flips for a source
        # agree, as do all wrong-to-correct flips. Preserve both multiplicities.
        for sign, count in ((-1, hits[j]), (1, 5-hits[j])):
            if not count:
                continue
            altered = drops.copy()
            altered[j] = 0. if first else max(0., best-(hits[j]+sign)/5)
            q = _probabilities(ids, altered, compatible, tau, uniform)
            diff = fsum(abs(x-y) for x, y in zip(p, q))/2
            values.extend([diff]*count)
            changes += count*(_weak_rank(q) != ranks)
    a = 0. if uniform else (.75 if compatible else 1.)
    return values, changes, a, a*tanh(1/(4*5*tau))


def _tv(values, changes, violations):
    """Nearest-rank P95 of all flips, preserving repeated zero outcomes."""
    if not values:
        return {k: None for k in ("flips", "tv_mean", "tv_p95", "tv_max", "violations",
                                  "rank_changes", "rank_change_rate")}
    n = len(values)
    ordered = sorted(values)
    return dict(flips=n, tv_mean=fmean(values), tv_p95=ordered[ceil(.95*n)-1], tv_max=ordered[-1],
                violations=violations, rank_changes=changes, rank_change_rate=changes/n)


def _draws(seed, h, drops, compatible, tau, uniform, cap, joint):
    """Reconstruct pre-cap choices even for historical logs without initial draws."""
    rng = Random(identity_hash(("instrdialogpp", seed, h, "selector")))
    available = dict.fromkeys(range(h), 10)

    def draw(ids):
        weights = _probabilities(ids, drops, compatible, tau, uniform)
        i = rng.choices(ids, weights=weights, k=1)[0]
        if not joint:
            rng.randrange(available[i])  # v7 moved this draw to a separate stream
        available[i] -= 1
        return i

    initial = [draw([i for i in available if available[i]]) for _ in range(min(10*h, 11))]
    if h == 1:
        initial.append(0)  # all ten memory examples used, one required repetition
    realized = initial.copy()
    excess = []
    if cap:
        used = Counter()
        for j, i in enumerate(initial):
            if used[i] == cap:
                excess.append(j)
            else:
                used[i] += 1
        for j in excess:
            i = draw([k for k in available if available[k] and used[k] < cap])
            realized[j] = i
            used[i] += 1
    return initial, realized, excess


def _stage(tag, h, log, previous):
    """Compute diagnostics from information available before the given task."""
    method = tag["method"]
    uniform = method == "U3"
    joint = tag["origin"] == "v7"
    tau = log["sddr_tau"]
    capped = method in {"C+", "U3", "D+", "Cap-only", "M+", "Joint"}
    cap = max(3, ceil(11/h)) if capped else None
    check(tau == (.2 if method in {"C+", "D+", "M+", "Temp-only", "U3", "Joint"} else .1)
          and log["sddr_epsilon"] == .25 and log.get("sddr_effective_task_cap") == cap
          and log.get("sddr_task_cap") == (3 if capped else None), "unexpected selector")
    rows = previous["holdout_forgetting_by_segment"]
    compat = set(log["compatible_task_ids"])
    check(len(rows) == h and compat <= set(range(h)), "nonhistorical monitor")
    if tag["origin"] == "v6-final":
        for j, row in enumerate(rows):
            labels = previous["v6_probes"][str(j)]
            check(len(labels) == 5 and set(labels.values()) <= {0, 1}
                  and sum(labels.values())/5 == row["accuracy"], "inconsistent probe hits")
    drops = [r["forgetting"] for r in rows]
    check(log["sddr_degradation"] == {str(i): d for i, d in enumerate(drops)}, "changed monitor")
    p = _probabilities(range(h), drops, compat, tau, uniform)
    check(log["sddr_initial_probabilities"] == {str(i): v for i, v in enumerate(p)}, "policy mismatch")
    initial, planned, excess = _draws(int(tag["seed"]), h, drops, compat, tau, uniform, cap, joint)
    check(excess == log.get("sddr_overflow_draw_indices", []), "cap redistribution mismatch")
    if tag["origin"] == "v6-final":
        check(initial == log["initial_draw_stages"] and len(excess) == log["redistributed_slots"]
              and bool(excess) == log["cap_triggered"], "pre-cap log mismatch")
    if joint:
        jrd = log["jrd"]
        check([r["stage"] for r in jrd["initial"]] == planned, "v7 initial plan mismatch")
        final = [r["stage"] for r in jrd["final"]]
        exchange = int(jrd["exchanged"])
        check(len(final) == 11 and sum(i != j for i, j in zip(final, planned)) == exchange,
              "v7 exchange mismatch")
    else:
        final = [r["stage"] for r in log["v6_slots"]]
        check(final == planned, "v6 plan mismatch")
        exchange = 0
    counts = Counter(final)
    check(counts == {int(k): v for k, v in log["replay_task_counts"].items()}
          and set(counts) <= set(range(h)) and max(counts.values()) <= (cap or 11), "replay histogram")
    ph = fsum(v*v for v in p)
    sh = sum(n*n for n in counts.values()) / 121
    meta = dict(**tag, task_index=h, cap=cap, cap_triggered=int(bool(excess)),
                redistributed_slots=len(excess))
    concentration = dict(**meta, prob_hhi=ph, slot_hhi=sh, prob_neff=1/ph, slot_neff=1/sh,
                         jrd_exchange=exchange)
    if joint:
        return concentration, None, []
    values, changes, a, bound = _flips(rows, compat, tau, uniform)
    tv = dict(**meta, tau=tau, a=a, m=5, tv_bound=bound,
              **_tv(values, changes, sum(x > bound+TOL for x in values)))
    return concentration, tv, values


def _outcomes(rows):
    check([int(t["task_index"]) for t in rows] == list(range(38)), "task sequence incomplete")
    final, changes = [], []
    for row in rows:
        n = int(row["n_eval"])
        d, f = int(row["diagonal_strict_correct"]), int(row["final_strict_correct"])
        check(n > 0 and 0 <= d <= n and 0 <= f <= n, "invalid task counts")
        final.append(f/n)
        changes.append((f-d)/n)
    check(changes[-1] == 0, "last diagonal mismatch")
    pf = sorted((100*max(0., -v) for v in changes[:-1]), reverse=True)
    return dict(Acc=fmean(final), BWT=fmean(changes[:-1]), Tail4_pp=fmean(pf[:4]))


def _joint(folder, seed):
    """Re-derive archived Joint outcomes from its own strict prediction records."""
    stamp = read(folder/"v7_complete.json")
    check(stamp["method"] == "Joint" and stamp["seed"] == seed and stamp["git_sha"] == V7_SHA
          and stamp["exit_code"] == 0 and stamp["adapter_sha256"] ==
          sha256(folder/"adapter/adapter_model.safetensors"), "v7 archive mismatch")
    order = signature()
    diagonal = []
    for i in sorted(order):
        correct, _ = _predictions(folder, order, i)
        diagonal.append(correct[i])
    scores = _outcomes([dict(task_index=i, n_eval=n, diagonal_strict_correct=diagonal[i],
                             final_strict_correct=correct[i]) for i, (_, n) in sorted(order.items())])
    final = read(folder/"final_metrics.json")["final"]
    close(scores["Acc"], final["eval.seen_avg_score"], "v7 accuracy")
    close(scores["BWT"], final["eval.bwt"], "v7 BWT")
    return dict(run_id=folder.name, origin="v7", backbone="llama", order="B",
                method="Joint", seed=seed, **scores)


def _inputs(root, assets, dest):
    tasks = defaultdict(list)
    for task in _csv_rows(dest/"tasks.csv"):
        tasks[task["run_id"]].append(task)
    runs = _csv_rows(dest/"runs.csv")
    check({r["run_id"] for r in runs} == set(tasks) and len(runs) == len(tasks), "run set mismatch")
    for row in runs:
        rid = row["run_id"]
        check(row["origin"] in {"v6", "v6-final"} and Path(rid).name == rid, "unexpected origin")
        scores = _outcomes(tasks[rid])
        for k, v in scores.items():
            close(float(row[k]), v, rid+" "+k)
        folder = (assets/"runs/v6/phase1" if row["origin"] == "v6" else root)/"runs"/rid
        stamp = read(folder/"v6_complete.json")
        check(stamp["git_sha"] == row["git_sha"] and stamp["config_sha256"] == row["config_sha256"]
              and stamp["adapter_sha256"] == row["adapter_sha256"], rid+" stamp mismatch")
        yield folder, dict(row, **scores)
    for seed in SEEDS:
        folder = assets/"runs/v7/phase1/runs"/f"v7_Joint_{seed}"
        yield folder, _joint(folder, seed)


def _rank(values):
    result = [None]*len(values)
    offset = 0
    for _, indices in groupby(sorted(range(len(values)), key=values.__getitem__), key=values.__getitem__):
        group = list(indices)
        for i in group:
            result[i] = offset + (len(group)+1)/2
        offset += len(group)
    return result


def _correlations(runs):
    subsets = defaultdict(list)
    for r in runs:
        if r["origin"] == "v7":
            subsets["v7_Joint"].append(r)
        else:
            subsets["controlled_v6"].append(r)
            subsets[r["backbone"]+"_"+r["order"]].append(r)
    for scope, data in sorted(subsets.items()):
        for exposure in EXPOSURES:
            for outcome in OUTCOMES:
                x, y = ([r[k] for r in data] for k in (exposure, outcome))
                eligible = len(x) >= 3 and len(set(x)) > 1 and len(set(y)) > 1
                yield dict(scope=scope, n_runs=len(data), exposure=exposure, outcome=outcome,
                           pearson=correlation(x, y) if eligible else None,
                           spearman=correlation(_rank(x), _rank(y)) if eligible else None)


def _aggregate(stages, tv, values):
    capped = stages[0]["cap"] is not None
    result = dict(cap_enabled=int(capped),
                  cap_trigger_rate=fmean(s["cap_triggered"] for s in stages) if capped else None,
                  redistributed_slots=sum(s["redistributed_slots"] for s in stages),
                  tv_bound_max=max((r["tv_bound"] for r in tv), default=None))
    return dict(**result, **_tv(values, sum(t["rank_changes"] for t in tv), sum(t["violations"] for t in tv)))


def export(root: Path, assets: Path, dest: Path):
    runs, stages, tv, groups, mixtures = [], [], [], [], []
    by_cell = defaultdict(list)
    by_mix = defaultdict(list)
    for folder, row in _inputs(Path(root), Path(assets), Path(dest)):
        tag = {k: row[k] for k in TAG}
        own, tests, values = [], [], []
        previous = None
        for h in range(38):
            train = read(folder/f"segment_{h:03d}/train_metrics.json")
            log = train["replay_log"]
            check(log["segment_id"] == h and train["holdout_n"] == 5, "bad training stage")
            if h:
                result, test, flips = _stage(tag, h, log, previous)
                own.append(result)
                if test:
                    tests.append(test)
                    values.extend(flips)
                    by_mix[test["tau"], test["a"]].append((test, flips))
            previous = train["holdout_audit"]
        check(len(values) == (0 if tag["origin"] == "v7" else 3515), "monitor flip count")
        check(sum(s["jrd_exchange"] for s in own) == 0 or row["origin"] == "v7", "unexpected exchange")
        avg = {k: fmean(s[k] for s in own) for k in EXPOSURES}
        if row["origin"] != "v7":
            close(avg["slot_neff"], float(row["mean_effective_sources"]), "effective sources")
        run = dict(**tag, **{k: row[k] for k in OUTCOMES}, **avg, **_aggregate(own, tests, values))
        runs.append(run)
        stages.extend(own)
        tv.extend(tests)
        by_cell[row["backbone"], row["order"], row["method"]].append((run, own, tests, values))

    for (b, order, method), cell in sorted(by_cell.items()):
        data, own, tests, flips = zip(*cell)
        agg = _aggregate(sum(own, []), sum(tests, []), sum(flips, []))
        row = dict(backbone=b, order=order, method=method, n_runs=len(cell))
        for k in (*OUTCOMES, *EXPOSURES):
            row[k] = fmean(x[k] for x in data)
            row[k+"_sd"] = stdev(x[k] for x in data) if len(cell)>1 else None
        groups.append(dict(**row, **agg))
    for (tau, a), cell in sorted(by_mix.items()):
        rows, arrays = zip(*cell)
        # Re-pool individual flips instead of averaging per-stage quantiles.
        stats = _tv([v for array in arrays for v in array], sum(t["rank_changes"] for t in rows),
                    sum(t["violations"] for t in rows))
        mixtures.append(dict(tau=tau, a=a, m=5, stages=len(rows), tv_bound=rows[0]["tv_bound"], **stats))
    for name, data in (("concentration_diagnostics", stages), ("tv_bound_audit", tv),
                       ("mechanism_runs", runs), ("mechanism_groups", groups),
                       ("tv_by_mixture", mixtures), ("concentration_correlations", list(_correlations(runs)))):
        _csv(Path(dest)/(name+".csv"), data)
    return dict(runs=len(runs), stages=len(stages), tv_stages=len(tv),
                flips=sum(t["flips"] for t in tv), violations=sum(t["violations"] for t in tv))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "assets", "dest"):
        parser.add_argument(arg, type=Path)
    print(export(**vars(parser.parse_args())))
