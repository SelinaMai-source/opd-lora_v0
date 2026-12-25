"""Recompute the v7 tables and resource decision from completed training attempts."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

from scripts.artifacts import sha256
from scripts.v6.report import (SCORES, SEEDS, _allocation, _csv, _predictions, _rate, _stats,
                               _table, _write, check, close, read, signature)

REPO = Path(__file__).resolve().parents[2]
V6 = REPO / "results/v6/phase1"
CORE = ("C+", "Local", "CE-Swap", "Joint")
OPTION = "Random-Swap"
METHODS = (*CORE, OPTION)
V6_METHODS = ("v6 M+", "v6 D", "v6 C", "v6 S", "v6 M")
PRIMARY = ("Local", "CE-Swap")
FORGET = ("PositiveForgetting_pp", "Tail4_pp", "WorstTask_pp")
BASE_COST = ("rollouts", "rollout_tokens", "teacher_calls", "effective_js", "train_sec",
             "monitor_sec", "eval_sec", "peak_vram", "wall_seconds")
COUNTS = ("attempted_rollouts", "generated_tokens", "quality_pass", "quality_reject", "student_prefix_js",
          "gold_prefix_js", "effective_js_rows", "effective_js_tokens", "teacher_calls", "teacher_tokens",
          "student_extra_forward", "skipped_js")
TIMES = ("train_sec", "monitor_sec", "train_exclusive_sec", "eval_sec")
PREFIX_KEYS = ("position", "mode", "quality_pass", "generated_tokens", "gold_tokens", "js_tokens",
               "teacher_tokens", "first_difference", "same_history", "changed_non_eos",
               "changed_eos", "eos_only", "gold_extra", "student_extra", "single_token", "gold_extra_non_eos", "student_extra_non_eos", "reason")
EXTRA = ("exchange_count", "exchange_rate", "opportunity_rate", "mean_priority_gain",
         "mean_actual_gain", "mean_effective_sources", "max_source_share",
         "unique_replay_sources", "unique_distillation_sources", "zero_js_sources", "empty_rate",
         "effective_js_tokens", "teacher_tokens", "student_prefix_js", "gold_prefix_js", "skipped_js",
         "quality_pass_rate", "fallback_rate", "gold_changed_non_eos", "gold_js_tokens")
FIELDS = (*SCORES, *FORGET, *BASE_COST)
SIZES = dict(stages=38, presentations=2117, replay_slots=407, updates=1059, final_predictions=1890)


def run_id(method, seed):
    return f"v7_{'Cplus' if method == 'C+' else method}_{seed}"


def _rows(path):
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _manifest():
    cells = {}
    for name in ("phase1_matrix.csv", "conditional_matrix.csv"):
        for row in _rows(REPO / "configs/v7" / name):
            check(row["run_id"] not in cells, "duplicate registration")
            cells[row["run_id"]] = row["config_sha256"]
    check(set(cells) == {run_id(m, s) for m in METHODS for s in SEEDS}, "incorrect matrix")
    configs = read(REPO/"configs/v7/registered_configs.json")
    check(set(configs) == set(cells), "incomplete portable configurations")
    for rid, cfg in configs.items():
        portable = json.dumps(cfg, sort_keys=True, allow_nan=False).encode()
        check(hashlib.sha256(portable).hexdigest() == cells[rid], rid+" configuration hash")
    return cells


def task_scores(rows):
    """Strict task macros. The last task has no post-learning interval."""
    check(len(rows) == 38 and [int(r["task_index"]) for r in rows] == list(range(38)), "task coverage")
    for row in rows:
        n = int(row["n_eval"])
        a, d = int(row["final_strict_correct"]), int(row["diagonal_strict_correct"])
        check(n > 0 and 0 <= a <= n and 0 <= d <= n, "strict correct count")
        close(float(row["Acc"]), a/n, "final accuracy")
        close(float(row["Learn"]), d/n, "learning accuracy")
    final = [int(r["final_strict_correct"])/int(r["n_eval"]) for r in rows]
    learned = [int(r["diagonal_strict_correct"])/int(r["n_eval"]) for r in rows]
    changes = [a-b for a, b in zip(final[:-1], learned[:-1])]
    pf = sorted([100*max(0., -v) for v in changes], reverse=True)
    return dict(Acc=fmean(final), Hist=fmean(final[:-1]), Learn=fmean(learned), BWT=fmean(changes),
                PositiveForgetting_pp=fmean(pf), Tail4_pp=fmean(pf[:4]), WorstTask_pp=pf[0])


def references():
    """Keep all v6 CSV values, verifying every strict metric against integer counts."""
    by_run = defaultdict(list)
    order = signature()
    for r in _rows(V6 / "tasks.csv"):
        check(order[int(r["task_index"])] == (r["task"], int(r["n_eval"])), "v6 order")
        by_run[r["run_id"]].append(r)
    result = []
    for r in _rows(V6 / "runs.csv"):
        metrics = task_scores(by_run[r["run_id"]])
        for name in ("Acc", "Learn", "Hist", "BWT"):
            close(float(r[name]), metrics[name], "v6 metric mismatch")
        result.append(dict(method="v6 "+r["method"], seed=int(r["seed"]),
                           **{k: metrics[k] if k in FORGET else float(r[k]) for k in FIELDS}))
    check(len(result) == 15 and {(r["method"], r["seed"]) for r in result}
          == {(m, s) for m in V6_METHODS for s in SEEDS}, "incomplete v6")
    return result


def check_plan(method, j, i, tasks, memories):
    """Verify the final plan without using model outcomes to make selection decisions."""
    n = 11 if i else 0
    initial, final = j["initial"], j["final"]
    positions = [x["position"] for x in initial]
    check(len(initial) == len(final) == len(set(positions)) == n
          and positions == [x["position"] for x in final] == sorted(positions)
          and all(0 <= p < 45+n for p in positions), "replay positions")
    scores = j["scores"]
    check(len(scores) == i and all(0 <= x <= 1 for x in scores.values()), "source scores")
    for plan in (initial, final):
        unique = set()
        for x in plan:
            k = x["stage"]
            check(0 <= k < i and x["source"] in scores and x["source_name"] == tasks[k][0]
                  and x["source"] == memories[k][0] and x["sha256"] in memories[k][1],
                  "replay provenance")
            unique.add((k, x["sha256"]))
        # At the second training stage only ten old examples exist for eleven slots.
        check(len(unique) == min(n, 10*i), "unexpected duplicate replay rows")
        if i:
            check(max(Counter(x["source"] for x in plan).values()) <= max(3, math.ceil(11/i)), "Cap3")
    before = Counter(x["source"] for x in initial)
    after = Counter(x["source"] for x in final)
    changes = [a["position"] for a, b in zip(initial, final) if a != b]
    top, reps = j["top"], j["representatives"]
    eligible = {x["source"] for x in initial if x["eligible"]}
    check(set(reps) == eligible and all(any(x["position"] == p and x["source"] == src and x["eligible"]
          for x in initial) for src, p in reps.items()), "illegal representative")
    check(len(set(top)) == len(top) == min(2, len(eligible)) and set(top) <= eligible
          and [scores[x] for x in top] == sorted((scores[x] for x in eligible), reverse=True)[:2],
          "invalid initial top two")
    c = j["external_best"]
    if c is not None:
        check(c in scores and c not in before, "invalid external source")
    valid = len(top) == 2 and j["donor"] is not None and c is not None
    gain = max(0., scores[c] - scores[top[1]]) if valid else 0.
    close(j["gain"], gain, "proxy gain")
    opportunity = bool(valid and scores[c] > scores[top[1]] + 1e-12)
    swapped = opportunity and method in ("Joint", "CE-Swap", OPTION)
    check(j["opportunity"] == opportunity and j["exchanged"] == swapped
          and changes == ([j["donor"]] if swapped else []), "exchange rule")
    if swapped:
        donor = j["donor"]
        check(donor not in reps.values() and set(before) < set(after) and len(after) == len(before)+1
              and max(after.values()) <= max(before.values())
              and set(after)-set(before) == {j["incoming"]}
              and (method == OPTION or j["incoming"] == c), "exchange did not preserve coverage")
    targets = [] if method == "C+" else list(top)
    selected = [reps[k] for k in targets]
    if swapped and method != "CE-Swap":
        targets[1], selected[1] = j["incoming"], j["donor"]
    check(set(targets) == set(j["targets"]) and len(j["targets"]) == len(targets)
          and sorted(selected) == sorted(j["selected"])
          and all(any(x["position"] == p and x["eligible"] and x["source"] == s for x in final)
                  for p, s in zip(selected, targets)), "incorrect distillation transfer")
    return before, after



def _stage(tag, tasks, i, train, ev, memories):
    method = tag["method"]
    log = train["replay_log"]
    plan = log["jrd"]
    n = 11 if i else 0
    total = 45+n
    check(log["segment_id"] == i and log["segment_name"] == tasks[i][0]
          and train["train.n_steps"] == train["batches"] == (total+1)//2
          and train["supervised_examples"] == log["presentations"] == total
          and log["n_current"] == 45 and train["n_replay"] == log["n_replay_actual"] == n
          and not train["skipped_unsupervised"], "fixed presentation budget")
    check(not train["holdout_in_train"] and not train["holdout_in_memory"]
          and not train["eval_split_read_for_selection"] and train["holdout_n"] == 5
          and train["holdout_seed"] == 456 and train["holdout_audit"]["fit_n"] == 45,
          "holdout leakage or size")
    check(train["lambda_opsd"] == (0. if method == "C+" else .2) and log["sddr_tau"] == .2
          and log["sddr_epsilon"] == .25 and log["sddr_task_cap"] == 3, "protocol drift")
    before, after = check_plan(method, plan, i, tasks, memories)
    slots = plan["final"]
    by_pos = {s["position"]: s for s in slots}
    alloc = Counter(s["stage"] for s in slots)
    check(alloc == {int(k): v for k, v in log["replay_task_counts"].items()}
          and [s["sha256"] for s in slots] == log["replay_example_sha256"]
          and list(by_pos) == log["replay_insertion_positions"], "replay counts and hashes")
    for k, key in (("sample_sha256", "sha256"), ("encoding_sha256", "encoding"),
                   ("lengths", "length"), ("reference_indices", "reference")):
        values = train["v7_"+k]
        check(len(values) == total and all(values[j] == row[key] for j, row in by_pos.items()),
              "mismatched actual training data "+k)
    check([v for j, v in enumerate(train["v7_sample_sha256"]) if j not in by_pos] == log["current_ids"],
          "current training rows changed")
    selected = train["v7_selected"]
    effective = train["v7_effective"]
    eligible = train["v7_eligible"]
    tokens = train["v7_rollout_tokens"]
    check(all(len(a) == total and all(type(v) is bool for v in a) for a in (eligible, selected, effective))
          and len(tokens) == total, "missing masks")
    check(all(not ok or (j in by_pos and by_pos[j]["eligible"] and by_pos[j]["length"] < 1024)
              for j, ok in enumerate(eligible)) and
          all(e <= s <= c and type(t) is int and 0 <= t <= 64*s
              for c, s, e, t in zip(eligible, selected, effective, tokens)), "rollout masks")
    check([j for j, flag in enumerate(selected) if flag] == sorted(plan["selected"])
          and sum(selected) == train["attempted_rollouts"] == train["rollout_sampled_examples"]
          and sum(effective) == train["effective_js_rows"] == train["opsd_effective_examples"]
          and sum(tokens) == train["generated_tokens"] == train["rollout_completion_tokens"]
          and train["effective_js_tokens"] == train["opsd_effective_tokens"]
          and all(type(train[k]) is int and train[k] >= 0 for k in COUNTS)
          and train["teacher_calls"] <= sum(selected) and sum(selected) <= min(2, i), "rollout counts")
    if method == "C+":
        check(not any(train[k] for k in COUNTS), "C+ has nonzero JS costs")
    key = dict(**tag, task_index=i, task=tasks[i][0])
    details = []
    for v in train["v7_prefixes"]:
        j = v["position"]
        check(j in by_pos and selected[j] and v["generated_tokens"] == tokens[j], "prefix identity")
        check(v["mode"] in ("skip", "student", "gold") and (v["mode"] != "skip") == effective[j]
              and ((v["mode"] == "student") == v["quality_pass"] or v["mode"] == "skip")
              and 0 <= v["js_tokens"] <= 64 and (v["js_tokens"] > 0) == effective[j],
              "prefix mode or effective scores")
        details.append(dict(**key, source_task=tasks[by_pos[j]["stage"]][0],
                            **{k: v[k] for k in PREFIX_KEYS}))
    check(sorted(v["position"] for v in details) == sorted(plan["selected"])
          and len(details) == train["quality_reject"] + train["quality_pass"]
          and sum(v["quality_pass"] for v in details) == train["quality_pass"]
          and sum(v["mode"] == "student" for v in details) == train["student_prefix_js"]
          and sum(v["mode"] == "gold" for v in details) == train["gold_prefix_js"]
          and sum(v["mode"] == "skip" for v in details) == train["skipped_js"]
          and sum(v["js_tokens"] for v in details) == train["effective_js_tokens"]
          and sum(v["teacher_tokens"] for v in details) == train["teacher_tokens"], "prefix counts")
    draws = Counter(s["stage"] for j, s in by_pos.items() if selected[j])
    used = Counter(s["stage"] for j, s in by_pos.items() if effective[j])
    hhi = sum((k/n)**2 for k in alloc.values()) if n else None
    diag = dict(**key, replay=n, initial_sources=len(before), sources=len(after),
                top_count=max(alloc.values(), default=0), top_share=_rate(max(alloc.values(), default=0), n),
                hhi=hhi, effective_sources=1/hhi if hhi else None, opportunity=plan["opportunity"],
                exchanged=plan["exchanged"], priority_gain=plan["gain"], actual_gain=plan["actual_gain"],
                rollouts=sum(selected), effective_js=sum(effective), allocation=_allocation(alloc, tasks),
                sampled_allocation=_allocation(draws, tasks), js_allocation=_allocation(used, tasks))
    check(0 <= train["monitor_seconds"] <= train["training_seconds"] and train["training_seconds"] > 0
          and ev["evaluation_seconds"] > 0 and ev["peak_gpu_bytes"] > 0, "elapsed time or memory")
    cost = dict(**key, presentations=total, updates=train["train.n_steps"], **{k: train[k] for k in COUNTS},
                train_sec=train["training_seconds"], monitor_sec=train["monitor_seconds"],
                train_exclusive_sec=train["training_exclusive_seconds"], eval_sec=ev["evaluation_seconds"],
                train_peak_gib=train["training_peak_gpu_bytes"]/2**30,
                monitor_peak_gib=train["monitor_peak_gpu_bytes"]/2**30,
                eval_peak_gib=ev["evaluation_peak_gpu_bytes"]/2**30, peak_vram=ev["peak_gpu_bytes"]/2**30)
    return diag, cost, details


def _collect(folder, method, seed, tasks, digest):
    rid = folder.name
    stamp = read(folder / "v7_complete.json")
    weights = folder / "adapter" / "adapter_model.safetensors"
    check(rid == run_id(method, seed) and stamp["method"] == method and stamp["seed"] == seed
          and stamp["wall_seconds"] > 0 and re.fullmatch("[0-9a-f]{40}", stamp["git_sha"])
          and stamp["config_sha256"] == digest and weights.stat().st_size > 0
          and sha256(weights) == stamp["adapter_sha256"], rid+" invalid completion record or adapter")
    final = read(folder / "final_metrics.json")
    check(final["run_id"] == rid and final["final"]["segment_id"] == 37
          and {p.name for p in folder.glob("segment_[0-9]*") if p.is_dir()} == {f"segment_{i:03d}" for i in tasks},
          rid+" missing or unexpected stages")
    tag = dict(run_id=rid, method=method, seed=seed)
    diagonal, diagnostics, costs, fallback = [], [], [], []
    memories, probe_ids = {}, {}
    replayed, distilled, attempted = set(), set(), set()
    for i in range(38):
        stage = folder / f"segment_{i:03d}"
        train, ev = read(stage/"train_metrics.json"), read(stage/"eval_metrics.json")
        diag, cost, events = _stage(tag, tasks, i, train, ev, memories)
        probes = train["v7_probes"]
        check(set(map(int, probes)) == set(range(i+1)), rid+" probe coverage")
        for k, probe in probes.items():
            check(len(probe) == 5 and all(0 <= v <= 1 for v in probe.values())
                  and probe_ids.setdefault(k, set(probe)) == set(probe), rid+" probe identity")
        log = train["replay_log"]
        check(len(set(log["memory_ids"])) == 10 and set(log["memory_ids"]) <= set(log["current_ids"]),
              rid+" invalid memory")
        memories[i] = (str(train["holdout_audit"]["original_segment_id"]), set(log["memory_ids"]))
        for slot in log["jrd"]["final"]:
            replayed.add(slot["stage"])
            if train["v7_effective"][slot["position"]]:
                distilled.add(slot["stage"])
            if train["v7_selected"][slot["position"]]:
                attempted.add(slot["stage"])
        diagnostics.append(diag)
        costs.append(cost)
        fallback.extend(events)
        correct, examples = _predictions(folder, tasks, i)
        check(ev["coverage"] == ("diagonal" if i < 37 else "final")
              and ev["evaluated_tasks"] == len(correct), f"{rid} stage {i} evaluation protocol")
        close(ev["current_acc"], correct[i]/tasks[i][1], f"{rid} stage {i} learning")
        diagonal.append(correct[i])
    rows = [dict(**tag, task_index=i, task=name, n_eval=n, diagonal_strict_correct=diagonal[i],
                 final_strict_correct=correct[i], Learn=diagonal[i]/n, Acc=correct[i]/n)
            for i, (name, n) in sorted(tasks.items())]
    check(len(examples) == 1890 and correct[37] == diagonal[37], rid+" final coverage")
    scores = dict(**task_scores(rows), Token_F1=fmean(x["token_f1"] for x in examples),
                  ROUGE_L=fmean(x["rouge_l"] for x in examples))
    for name, field in SCORES.items():
        close(scores[name], ev[field], f"{rid} final {name}")
        close(scores[name], final["final"]["eval."+field], f"{rid} saved {name}")
    empty = sum(not x["raw_generated_output"].strip() for x in examples)
    counts = {k: sum(c[k] for c in costs) for k in (*COUNTS, "presentations", "updates")}
    times = {k: math.fsum(c[k] for c in costs) for k in TIMES}
    active = diagnostics[1:]
    gold = [v for v in fallback if v["mode"] == "gold"]
    n = counts["attempted_rollouts"]
    run = dict(**tag, **scores, **counts, **times, stages=len(rows), replay_slots=sum(d["replay"] for d in active),
               final_predictions=len(examples), empty_count=empty, empty_rate=empty/len(examples),
               peak_vram=max(c["peak_vram"] for c in costs),
               **{k: stamp[k] for k in ("wall_seconds", "adapter_sha256", "git_sha", "config_sha256")},
               rollouts=n, rollout_tokens=counts["generated_tokens"], effective_js=counts["effective_js_rows"],
               quality_pass_rate=_rate(counts["quality_pass"], n), fallback_rate=_rate(len(gold), n),
               gold_changed_non_eos=sum(v["changed_non_eos"] for v in gold),
               gold_js_tokens=sum(v["js_tokens"] for v in gold),
               gold_eos_only=sum(v["eos_only"] for v in gold), gold_single_token=sum(v["single_token"] for v in gold),
               gold_same_history=sum(v["same_history"] for v in gold),
               gold_longer_tokens=sum(v["gold_extra"] for v in gold),
               student_longer_tokens=sum(v["student_extra"] for v in gold),
               mean_top_share=fmean(d["top_share"] for d in active),
               max_source_share=max(d["top_share"] for d in active),
               mean_sources=fmean(d["sources"] for d in active), unique_replay_sources=len(replayed),
               unique_distillation_sources=len(distilled), unique_attempted_sources=len(attempted),
               zero_js_sources=37-len(distilled), mean_effective_sources=fmean(d["effective_sources"] for d in active),
               exchange_count=sum(d["exchanged"] for d in active), exchange_rate=fmean(d["exchanged"] for d in active),
               opportunity_rate=fmean(d["opportunity"] for d in active),
               mean_priority_gain=fmean(d["priority_gain"] for d in active),
               mean_actual_gain=fmean(d["actual_gain"] for d in active))
    check(all(run[k] == size for k, size in SIZES.items()) and n <= 73, rid+" budget")
    return run, rows, diagnostics, costs, fallback



def _pairs(runs, external):
    """Pair only equal seeds. Forgetting improvement has the opposite sign to the raw difference."""
    by_key = {(r["method"], r["seed"]): r for r in runs + external}
    rows, summary = [], {}
    for method in (*PRIMARY, "C+", *V6_METHODS, OPTION):
        pair = "Joint-"+method
        sub = []
        for seed in SEEDS:
            a, b = by_key.get(("Joint", seed)), by_key.get((method, seed))
            if not a or not b:
                continue
            delta = dict(pair=pair, seed=seed, **{k+"_pp": 100*(a[k]-b[k]) for k in SCORES},
                         **{k: a[k]-b[k] for k in FORGET},
                         **{"delta_"+k: a[k]-b[k] for k in BASE_COST},
                         Tail4_improvement_pp=b["Tail4_pp"]-a["Tail4_pp"],
                         rollout_saving=_rate(b["rollouts"]-a["rollouts"], b["rollouts"]),
                         train_saving=_rate(b["train_sec"]-a["train_sec"], b["train_sec"]))
            rows.append(delta)
            sub.append(delta)
        if sub:
            summary[pair] = dict(n=len(sub), wins=sum(d["Acc_pp"] > 0 for d in sub),
                                 tail_wins=sum(d["Tail4_improvement_pp"] > 0 for d in sub),
                                 seeds=[d["seed"] for d in sub], min_delta_acc_pp=min(d["Acc_pp"] for d in sub),
                                 **{k: _stats([d[k] for d in sub]) for k in sub[0]
                                    if k not in ("pair", "seed") and all(d[k] is not None for d in sub)})
    return rows, summary


def routes(p):
    check(p["n"] == 3, "need three paired seeds")
    delta = p["Acc_pp"]["mean"]
    tail = p["Tail4_improvement_pp"]["mean"]
    return dict(accuracy=delta >= 1.0 and p["wins"] >= 2 and tail >= 0,
                retention=delta >= -.5 and tail >= 3.0 and p["tail_wins"] >= 2)


def decide(runs, paired):
    by_key = {(r["method"], r["seed"]): r for r in runs}
    check(len(by_key) == len(runs), "duplicate training cell")
    core = all((m, s) in by_key for m in CORE for s in SEEDS)
    result = dict(core_complete=core, core_green=False, decision="BLOCKED", random_swap="not_triggered",
                  independent_ranking_support=None)
    if not core:
        return result
    effects = {m: paired["Joint-"+m] for m in PRIMARY}
    cp = paired["Joint-C+"]
    checks = {m: routes(p) for m, p in effects.items()}
    a, b = [all(r[k] for r in checks.values()) for k in ("accuracy", "retention")]
    joint = [by_key["Joint", s] for s in SEEDS]
    protections = dict(learn_local=effects["Local"]["Learn_pp"]["mean"] >= -1.,
                       learn_ce_swap=effects["CE-Swap"]["Learn_pp"]["mean"] >= -1.,
                       acc_cplus=cp["Acc_pp"]["mean"] >= -1.,
                       acc_v6_mplus=paired["Joint-v6 M+"]["Acc_pp"]["mean"] >= -1.,
                       every_seed_cplus=cp["min_delta_acc_pp"] >= -4.,
                       exchange_every_run=all(r["exchange_count"] > 0 for r in joint),
                       integrity=True)
    green = (a or b) and all(protections.values())
    partial = any(p["Acc_pp"]["mean"] > 0 or p["Tail4_improvement_pp"]["mean"] > 0 for p in effects.values())
    verdict = "GREEN" if green else ("YELLOW" if partial and protections["every_seed_cplus"] else "RED")
    result.update(decision=verdict, core_green=green, route_a=a, route_b=b, route_checks=checks,
                  route=("A" if a else "B") if green else None, protections=protections,
                  intervention_too_rare=any(r["exchange_count"]/37 < .05 for r in joint))
    extra = paired.get("Joint-Random-Swap")
    check(not extra or green, "Random-Swap requires a GREEN core")
    if green:
        result["random_swap"] = "pending"
        if extra and extra["n"] == 3:
            check_extra = routes(extra)
            result.update(random_swap="complete", random_routes=check_extra,
                          independent_ranking_support=any(check_extra.values()))
    return result


def _groups(rows, keys):
    result = {}
    for method in dict.fromkeys(r["method"] for r in rows):
        data = [r for r in rows if r["method"] == method]
        result[method] = dict(n=len(data), seeds=[r["seed"] for r in data],
                              **{key: _stats([r[key] for r in data]) for key in keys
                                 if all(r[key] is not None for r in data)})
    return result


def _summarize(runs, external):
    pairs, paired = _pairs(runs, external)
    decision = decide(runs, paired)
    n = len(runs)
    complete = n == (15 if decision["core_green"] else 12) and decision["core_complete"]
    summary = dict(protocol="controlled_v7", completed=n, planned=15 if decision["core_green"] else 12,
                   status="manual_review" if complete else "incomplete", auto_continue=False,
                   methods=_groups(runs, (*FIELDS, *EXTRA)), references=_groups(external, FIELDS),
                   paired=paired, sum_run_wall_seconds=math.fsum(r["wall_seconds"] for r in runs), **decision)
    return pairs, summary


def _validation(runs):
    n = len(runs)
    totals = {k: sum(r[k] for r in runs) for k in SIZES}
    check(all(totals[k] == n*v for k, v in SIZES.items()), "incorrect totals")
    check(len({r["git_sha"] for r in runs}) == 1, "training revision changed")
    check(all(0 <= r["rollouts"] <= 73 and r["effective_js"] <= r["rollouts"] for r in runs),
          "per-run rollout cap")
    return dict(completed=n, git_sha=runs[0]["git_sha"], counts=totals, verified_cells=[
        {k: r[k] for k in ("run_id", "adapter_sha256", "config_sha256", *SIZES, "rollouts", "effective_js")}
        for r in runs], checks=["raw_prediction_indices", "strict_counts", "diagonal_final",
                                "holdout_exclusion", "source_hashes", "post_exchange_encodings",
                                "distillation_assignment", "prefix_counts", "adapter_sha256", "fixed_budget"],
                max_rollouts=max(r["rollouts"] for r in runs))


def _fmt(s, pct=False, diff=False):
    scale = 100 if pct else 1
    mean = format(scale*s["mean"], "+.2f" if diff else ".2f")
    return mean if s["sd"] is None else f'{mean} ± {scale*s["sd"]:.2f}'


def _averages(lines, groups):
    _table(lines, ["方法", "n", "Acc", "Hist", "Learn", "BWT", "Token F1", "ROUGE-L"],
           ([m, r["n"], *[_fmt(r[k], True) for k in ("Acc", "Hist", "Learn", "BWT", "Token_F1", "ROUGE_L")]]
            for m, r in groups.items()))
    _table(lines, ["方法", "平均正遗忘", "Tail4", "最差任务", "Rollouts", "生成 token", "有效 JS", "教师前向"],
           ([m, *[_fmt(r[k]) for k in (*FORGET, "rollouts", "rollout_tokens", "effective_js", "teacher_calls")]]
            for m, r in groups.items()))
    _table(lines, ["方法", "训练 s", "监控 s", "评测 s", "整次耗时 s", "显存峰值 GiB"],
           ([m, *[_fmt(r[k]) for k in ("train_sec", "monitor_sec", "eval_sec", "wall_seconds", "peak_vram")]]
            for m, r in groups.items()))


def _compare(summary):
    lines = ["# v6 与 v7 的同种子比较", "",
             "两版使用同一 Llama 3.1 8B Instruct 和 InstrDialog++ 顺序 B。v6 取自冻结的"
             "[逐次指标](../../v6/phase1/runs.csv)和[任务计数](../../v6/phase1/tasks.csv)。"
             "分数以百分数列示，BWT 和三种遗忘量用百分点。表中给出均值及样本标准差。", "",
             "v6 M+ 与 v7 共用 τ = 0.2 和 Cap3。v7 为回放来源和样本分离随机流，实际轨迹可能变化。v6 用格式兼容和反事实 Bernoulli 门控，质量未过时跳过蒸馏。"
             "v7 允许跨格式候选，每阶段最多两个来源，质量未过时使用固定训练参考前缀。"
             "v7 与 v6 的分数和开销差同时包含这些协议变化，联合决策的贡献由 v7 内部同协议对照衡量。", ""]
    _averages(lines, {**summary["references"], **summary["methods"]})
    lines.append("[两版逐次数据](v6_vs_v7.csv) · [Joint 同种子差值](paired_differences.csv)\n")
    return "\n".join(lines)


def _report(runs, summary):
    groups, pairs = summary["methods"], summary["paired"]
    lines = ["# Joint Replay and Distillation · Phase 1", "",
             f'完成 {len(runs)} 次运行。核心判定为 **{summary["decision"]}**。'
             "单张 RTX 4090 D，Llama 3.1 8B Instruct，InstrDialog++ 顺序 B。"
             "每次独立冷启动，使用 38 个任务、2,117 次呈现、407 次回放和 1,059 次优化更新。", "",
             "[环境与资产](../../../docs/v7/asset_audit.md) · [训练协议](../../../docs/v7/preregistration.md) · "
             "[完整配置](../../../configs/v7/registered_configs.json) · [复现与环境](../../../docs/v7/reproduction.md) · [两版对照](v6_vs_v7.md)", "",
             "## 逐种子结果", "",
             "Acc、Hist、Learn 按任务宏平均，Token F1 和 ROUGE-L 按终局样本平均。"
             "分数以百分数表示，BWT 和各遗忘量以百分点表示。前三十七个历史任务分别计算学习时到终局的正向降幅，"
             "Tail4 取其中最大的四个降幅的均值。", ""]
    _table(lines, ["方法", "种子", "Acc", "Hist", "Learn", "BWT", "平均正遗忘", "Tail4", "最差任务", "交换", "Rollouts", "有效 JS"],
           ([r["method"], r["seed"], *[f"{100*r[k]:.2f}" for k in ("Acc", "Hist", "Learn", "BWT")],
             *[f"{r[k]:.2f}" for k in FORGET], r["exchange_count"], r["rollouts"], r["effective_js"]] for r in runs))
    lines += ["## 均值与样本标准差", "", "训练耗时包含监控。评测单列，整次耗时还包含加载与导出。", ""]
    _averages(lines, groups)
    lines += ["## 同种子对照", "",
              "Δ 为 Joint 减去对照。Tail4 改善量为对照减去 Joint。胜数依据未舍入值。"
              "任务与种子不可互相替代，三种子结果仅用于内部资源决策。", ""]
    _table(lines, ["对照", "Acc 胜数", "ΔAcc", "ΔHist", "ΔLearn", "ΔBWT", "Tail4 改善", "Tail4 胜数"],
           ([k.removeprefix("Joint-"), f'{r["wins"]}/{r["n"]}',
             *[_fmt(r[field], diff=True) for field in ("Acc_pp", "Hist_pp", "Learn_pp", "BWT_pp", "Tail4_improvement_pp")],
             f'{r["tail_wins"]}/{r["n"]}'] for k, r in pairs.items()))
    lines += ["## 交换与蒸馏", "", "交换率和机会率以每次运行的 37 个有历史阶段为分母。"
              "代理增益按同样口径平均。有效来源数为各阶段回放频率平方和的倒数。"
              "零 JS 来源计数覆盖 37 个可能被回放的来源。", ""]
    _table(lines, ["方法", "交换率 %", "机会率 %", "机会增益", "实际增益", "有效来源", "零 JS 来源"],
           ([m, _fmt(s["exchange_rate"], True), _fmt(s["opportunity_rate"], True),
             *[_fmt(s[k]) for k in ("mean_priority_gain", "mean_actual_gain", "mean_effective_sources", "zero_js_sources")]]
            for m, s in groups.items()))
    lines += ["质量通过率和参考前缀使用率以尝试次数为分母。非 EOS 历史改变数只计参考回退时对齐位置内"
              "条件历史发生变化的非 EOS 预测。额外长度独立统计。", ""]
    _table(lines, ["方法", "质量通过 %", "使用参考 %", "学生 JS", "参考 JS", "JS token", "参考 JS token",
                   "非 EOS 历史改变数", "教师 token", "空白率 %"],
           ([m, *[_fmt(s[k], True) if k in s else "—" for k in ("quality_pass_rate", "fallback_rate")],
             *[_fmt(s[k]) for k in ("student_prefix_js", "gold_prefix_js", "effective_js_tokens",
                                     "gold_js_tokens", "gold_changed_non_eos", "teacher_tokens")],
             _fmt(s["empty_rate"], True)] for m, s in groups.items()))
    lines += ["## 预注册判断", ""]
    if summary["core_complete"]:
        for key, value in summary["route_checks"].items():
            lines.append(f'- 相对 {key}，准确率路线{"通过" if value["accuracy"] else "未通过"}，'
                         f'保留路线{"通过" if value["retention"] else "未通过"}。')
        failed = [k for k, ok in summary["protections"].items() if not ok]
        lines.append("- 未通过的保护项为 " + "、".join(failed) + "。" if failed else "- 共同保护条件全部通过。")
        if summary["intervention_too_rare"]:
            lines.append("- 至少一个 Joint 种子的交换率低于 5%，存在干预过少风险。")
        if summary["random_swap"] == "not_triggered":
            lines.append("- 核心判定未触发 Random-Swap，持续遗忘排序的独立贡献未经随机交换训练对照检验。")
        elif summary["random_swap"] == "pending":
            lines.append("- Random-Swap 尚未完整。")
        elif summary["independent_ranking_support"]:
            lines.append("- Joint 对 Random-Swap 至少通过一条路线。")
        else:
            lines.append("- Joint 对 Random-Swap 两条路线均未通过，排序的独立贡献缺少充分支持。")
    else:
        lines.append("核心矩阵尚未完成，不能作三种子判定。")
    lines += ["", "[逐次结果](runs.csv) · [逐任务计数](tasks.csv) · [配对差值](paired_differences.csv) · "
              "[回放诊断](replay_diagnostics.csv) · [遗忘量](forgetting_metrics.csv) · "
              "[前缀诊断](fallback_diagnostics.csv) · [计算成本](compute_costs.csv) · "
              "[机器判定](decision_summary.json) · [验证记录](validation_report.json)", ""]
    return "\n".join(lines)



def concentration(tasks, events):
    """Descriptive influence in the complete paired cells, never a substitute estimate."""
    scores, counts = defaultdict(dict), defaultdict(dict)
    sizes, names = {}, {}
    for r in tasks:
        i = int(r["task_index"])
        key = r["method"], int(r["seed"])
        scores[key][i] = float(r["Acc"])
        counts[key][i] = int(r["final_strict_correct"])
        check(sizes.setdefault(i, int(r["n_eval"])) == int(r["n_eval"]), "unpaired task totals")
        names[i] = r["task"].split("_")[0]
    rows = []
    for m in (*PRIMARY, "C+", OPTION):
        if not all((method, s) in scores for method in (m, "Joint") for s in SEEDS):
            continue
        delta = [[100*(scores["Joint", s][i]-scores[m, s][i]) for i in range(38)] for s in SEEDS]
        task_means = [fmean(v) for v in zip(*delta)]
        # All cells evaluate the same rows within each task. Count signed
        # differences exactly so a cancellation cannot turn a tie into a win.
        wins = sum(sum(counts["Joint", s][i] - counts[m, s][i] for s in SEEDS) > 0
                   for i in range(38))
        biggest = max(range(38), key=task_means.__getitem__)
        by_seed = list(map(fmean, delta))
        rows.append(dict(comparator=m, delta_acc_pp=fmean(by_seed), delta_without_42_pp=fmean([by_seed[0], by_seed[2]]),
                         highest_task=names[biggest], largest_task_contribution_pp=task_means[biggest]/38,
                         delta_without_top_task_pp=fmean(task_means[:biggest]+task_means[biggest+1:]),
                         positive_tasks=wins))
    gold = [e for e in events if e["mode"] == "gold"]
    result = dict(by_comparator=rows, fallback_events=len(gold),
                  gold_js_token_share=_rate(sum(e["js_tokens"] for e in gold),
                                            sum(e["js_tokens"] for e in events)),
                  gold_teacher_token_share=_rate(sum(e["teacher_tokens"] for e in gold),
                                                 sum(e["teacher_tokens"] for e in events)),
                  only_eos_history_changed=sum(e["eos_only"] for e in gold),
                  changed_non_eos_history=sum(e["changed_non_eos"] > 0 for e in gold),
                  single_token=sum(e["single_token"] for e in gold),
                  extra_gold_positions=sum(e["gold_extra"] for e in gold),
                  extra_student_positions=sum(e["student_extra"] for e in gold))
    return result


def _extra(summary):
    info = summary["concentration"]
    lines = ["## 事后敏感性与开销", "",
             "主判定始终使用三个种子、38 个任务。以下诊断分别去掉种子 42，或去掉各对比中"
             "平均差值最大的任务，重新等权计算 Joint 相对对照的 Acc 差值（百分点）。"
             "单任务贡献是该任务平均差值除以 38。", ""]
    _table(lines, ["对照", "整体", "无 42", "最大差值任务", "贡献", "去掉该任务", "均值为正的任务数"],
           ([r["comparator"], f'{r["delta_acc_pp"]:+.2f}', f'{r["delta_without_42_pp"]:+.2f}',
             r["highest_task"], f'{r["largest_task_contribution_pp"]:+.2f}',
             f'{r["delta_without_top_task_pp"]:+.2f}', r["positive_tasks"]] for r in info["by_comparator"]))
    if info["fallback_events"]:
        lines += [f'全部蒸馏运行中，参考回退贡献了 {info["gold_js_token_share"]:.1%} 的 JS 位置和 '
                  f'{info["gold_teacher_token_share"]:.1%} 的非填充教师 token。'
                  f'{info["fallback_events"]} 条回退中，{info["changed_non_eos_history"]} 条在对齐位置上改变了非 EOS 的条件历史，'
                  f'{info["only_eos_history_changed"]} 条只改变 EOS 位置的历史，{info["single_token"]} 条为单 token 参考。'
                  f'参考额外位置共 {info["extra_gold_positions"]} 个，学生额外位置共 {info["extra_student_positions"]} 个。'
                  '这些量描述 token 负担。未单独计时两种路径，无法估计回退本身造成的净时延。', ""]
    if summary["core_complete"]:
        lines += ["[冻结状态与恢复诊断](mechanisms.md) · [结论、图表与后续建议](../../../docs/v7/final_review.md)", ""]
    return "\n".join(lines)


def _forgetting(tasks):
    by_run = defaultdict(list)
    for row in tasks:
        if int(row["task_index"]) < 37:
            by_run[row["run_id"]].append(row)
    for group in by_run.values():
        for rank, row in enumerate(sorted(group, key=lambda r: max(0., r["Learn"]-r["Acc"]), reverse=True), 1):
            yield dict(**row, PF_pp=100*max(0., row["Learn"]-row["Acc"]), rank=rank,
                       top_four=rank <= 4, worst=rank == 1)


def _exports(dest, runs, tasks, diagnostics, costs, events, require_complete):
    external = references()
    pairs, summary = _summarize(runs, external)
    check(not require_complete or summary["status"] == "manual_review",
          f'Only {len(runs)}/{summary["planned"]} verified cells')
    validation = _validation(runs)
    summary["concentration"] = concentration(tasks, events)
    report = _report(runs, summary)+"\n"+_extra(summary)
    def payload(obj):
        return json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+"\n"
    data, verified = payload(summary), payload(validation)
    dest.mkdir(parents=True, exist_ok=True)
    for name, records in (("runs", runs), ("tasks", tasks), ("replay_diagnostics", diagnostics),
                          ("compute_costs", costs), ("forgetting_metrics", list(_forgetting(tasks)))):
        _csv(dest/f"{name}.csv", records)
    _csv(dest/"paired_differences.csv", pairs, ["pair", "seed", *[k+"_pp" for k in SCORES], *FORGET,
                                                *["delta_"+k for k in BASE_COST],
                                                "Tail4_improvement_pp", "rollout_saving", "train_saving"])
    _csv(dest/"fallback_diagnostics.csv", events, ["run_id", "method", "seed", "task_index", "task",
                                                   "source_task", *PREFIX_KEYS])
    _csv(dest/"v6_vs_v7.csv", [{k: r[k] for k in ("method", "seed", *FIELDS)} for r in external+runs])
    _write(dest/"report.md", report)
    _write(dest/"v6_vs_v7.md", _compare(summary))
    _write(dest/"validation_report.json", verified)
    _write(dest/"decision_summary.json", data)
    return summary


def generate(root: Path, dest: Path, require_complete: bool = False):
    """Re-read all completed attempts, including their private evaluation records."""
    runs, tasks, diagnostics, costs, events = [], [], [], [], []
    order = signature()
    matrix = _manifest()
    for method in METHODS:
        for seed in SEEDS:
            folder = Path(root)/"runs"/run_id(method, seed)
            if not (folder/"v7_complete.json").is_file():
                continue
            run, t, d, c, e = _collect(folder, method, seed, order, matrix[folder.name])
            runs.append(run)
            tasks.extend(t)
            diagnostics.extend(d)
            costs.extend(c)
            events.extend(e)
    check(runs, "No completed v7 runs")
    return _exports(Path(dest), runs, tasks, diagnostics, costs, events, require_complete)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--require-complete", action="store_true")
    args = cli.parse_args()
    result = generate(args.root, args.dest, args.require_complete)
    print(f'{result["completed"]}/{result["planned"]} · {result["decision"]}')
