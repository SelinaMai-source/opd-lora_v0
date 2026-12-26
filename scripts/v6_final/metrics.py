"""Validate each controlled_v6 cell from prediction records, then export safe counts."""
from __future__ import annotations

import argparse
import csv
from collections import Counter
import math
from pathlib import Path
import re
from statistics import fmean

import yaml

from scripts.artifacts import sha256
from scripts.v6 import report as old
from scripts.v6.report import check, close, read

REPO = Path(__file__).resolve().parents[2]
CE = {"C", "C+", "U3", "Temp-only", "Cap-only"}
DISTILL = {"D", "D+"}
CAPPED = {"C+", "D+", "U3", "Cap-only"}
WARM = {"C+", "D+", "U3", "Temp-only"}
V6_TRAINING = "7c0229d0381f64eb88ba5cae0d4c78c5ec2b7212"


def _order(order):
    rows = read(REPO/"configs/v6_final/order_manifest.json")["orders"][order]["tasks"]
    tasks = {i: (r["task"], r["n_eval"]) for i, r in enumerate(rows)}
    original = [str(r["original_segment_id"]) for r in rows]
    check(len(tasks) == 38 and len(set(original)) == 38 and sum(n for _, n in tasks.values()) == 1890,
          "incomplete task order")
    return tasks, original


def _signature(folder, row):
    rid, method = row["run_id"], row["method"]
    cfg = yaml.safe_load((folder/"config_snapshot.yaml").read_text())
    v, t, r, l = (cfg[k] for k in ("v31", "train", "replay", "lora"))
    check(folder.name == rid == v["run_id"] and method in CE | DISTILL and cfg["controlled_v6"]
          and cfg["v6_method"] == method and cfg["seed"] == v["seed"] == row["seed"]
          and v["stream"] == "instrdialogpp" and v["backbone"] == row["backbone"]
          and v["order_seed"] == row["order_seed"] == {"B": 2027, "C": 2028, "D": 2029}[row["order"]]
          and v["training_protocol_id"] == "controlled_v6" and v["monitor_seed"] == 456,
          rid+" identity")
    check((t["batch_size"], t["lr"], t["weight_decay"], t["epochs_per_segment"], t["grad_clip_norm"])
          == (2, .0002, .01, 1, None) and cfg["model"]["torch_dtype"] == "bfloat16"
          and (l["r"], l["alpha"], l["dropout"], l["target_modules"]) == (16, 32, .05, ["q_proj", "v_proj"])
          and r["sddr_tau"] == (.2 if method in WARM else .1) and r["sddr_epsilon"] == .25
          and r.get("sddr_task_cap") == (3 if method in CAPPED else None)
          and cfg["ce_opsd"]["lambda_opsd"] == row["weight"] == (.2 if method in DISTILL else 0.),
          rid+" training protocol")
    if method in DISTILL:
        op = cfg["opsd"]
        check((op["gate_scope"], op["beta"], op["divergence"], op["rollout_max_new_tokens"],
               op["rollout_temperature"], op["require_positive_f1"], op["max_length_ratio"],
               op["short_answer_max_words"]) == ("compat_replay", .5, "jsd", 64, .5, True, 4., 0),
              rid+" distillation drift")


def _probabilities(method, log, previous, original):
    i = len(previous)
    check(log["sampler"] == ("uniform" if method == "U3" else "sddr")
          and log["sddr_tau"] == (.2 if method in WARM else .1) and log["sddr_epsilon"] == .25,
          "sampling protocol")
    monitor = log["v6_monitor"]
    initial = log["sddr_initial_probabilities"]
    check(set(monitor) == set(original[:i]) and set(initial) == set(map(str, range(i))), "historical sources")
    if not i:
        return
    compat = sum(r["compatible"] for r in monitor.values())
    peak = max(r["forgetting"] for r in previous)
    raw = [math.exp((r["forgetting"]-peak)/log["sddr_tau"]) for r in previous]
    norm = math.fsum(raw)
    for k, prev in enumerate(previous):
        v = monitor[original[k]]
        check(v["stage"] == k and v["m"] == 5 and v["first"] == (k == i-1)
              and v["accuracy"] == prev["accuracy"] and v["peak"] == prev["best_historical_accuracy"]
              and v["degradation"] == prev["forgetting"], "noncausal or misaligned monitor snapshot")
        p = raw[k]/norm
        if compat:
            p = .75*p + (.25/compat if v["compatible"] else 0.)
        if method == "U3":
            p = 1/i
        close(initial[str(k)], p, "initial replay probability")
        close(v["p"], p, "monitor probability")


def _allocation(method, log, memory):
    i = len(memory)
    slots = log["v6_slots"]
    budget = 11 if i else 0
    chosen = [s["stage"] for s in slots]
    positions = [s["position"] for s in slots]
    draws = log["initial_draw_stages"]
    check(len(slots) == len(draws) == budget and all(0 <= k < i for k in draws)
          and positions == sorted(set(positions)) == log["replay_insertion_positions"]
          and all(0 <= j < budget+45 for j in positions)
          and [s["sha256"] for s in slots] == log["replay_example_sha256"]
          and all(0 <= s["stage"] < i and s["sha256"] in memory[s["stage"]] for s in slots)
          and len({(s["stage"], s["sha256"]) for s in slots}) == min(10*i, budget),
          "invalid memory source or replay budget")
    check(Counter(chosen) == {int(k): v for k, v in log["replay_task_counts"].items()}, "source counts")
    excess = []
    if method in CAPPED:
        limit = max(3, math.ceil(11/i)) if i else 0
        check(log["sddr_task_cap"] == 3 and log["sddr_effective_task_cap"] == limit
              and log["sddr_cap_relaxed"] == (limit > 3)
              and max(Counter(chosen).values(), default=0) <= limit, "Cap3")
        used = Counter()
        for j, k in enumerate(draws):
            used[k] += 1
            if used[k] > limit:
                excess.append(j)
    else:
        check(log.get("sddr_task_cap") is None, "unexpected cap")
    check([j for j in range(budget) if draws[j] != chosen[j]] == excess
          and log.get("sddr_overflow_draw_indices", []) == excess
          and log["redistributed_slots"] == len(excess) and log["cap_triggered"] == bool(excess),
          "invalid redistribution")


def _probes(audit, identities, peaks, fit, i):
    probes = audit["v6_probes"]
    rows = audit["holdout_forgetting_by_segment"]
    check(set(probes) == set(map(str, range(i+1))) and len(rows) == i+1, "probe coverage")
    for k, r in enumerate(rows):
        scores = probes[str(k)]
        check(len(scores) == 5 and set(scores).isdisjoint(fit[k])
              and set(scores) == identities.setdefault(k, set(scores))
              and all(v in (0, 1) for v in scores.values()), "probe leakage, identity or strict score")
        acc = sum(scores.values())/5
        best = peaks.get(k, acc)
        check(r["segment_id"] == k, "monitor order")
        close(r["accuracy"], acc, "per-probe accuracy")
        close(r["best_historical_accuracy"], best, "pre-update monitor peak")
        close(r["forgetting"], max(0., best-acc), "monitor drop")
        peaks[k] = max(best, acc)
    return rows


def _supervision(method, log, t):
    distill = method in DISTILL
    scope = [False]*log["presentations"]
    for slot in log["v6_slots"]:
        scope[slot["position"]] = distill and log["v6_monitor"][slot["source"]]["compatible"]
    elig = [ok and length < 1024 for ok, length in zip(scope, t["v6_lengths"], strict=True)]
    check(log["opsd_eligible"] == scope and t["v6_eligible"] == t["v6_selected"] == elig
          and not t["v6_decisions"] and t["lambda_opsd"] == (.2 if distill else 0.)
          and t["rollout_sampled_examples"] == sum(elig), "wrong rollout scope or unexpected RRD")
    effective, tokens = t["v6_effective"], t["v6_rollout_tokens"]
    check(all(e <= s and type(n) is int and 0 <= n <= 64*s
              for s, e, n in zip(elig, effective, tokens, strict=True))
          and sum(tokens) == t["rollout_completion_tokens"]
          and sum(effective) == t["opsd_effective_examples"]
          and 0 <= t["teacher_calls"] <= sum(elig), "invalid distillation cost")
    if not distill:
        check(t["opsd_skipped_lambda"] and t["opsd_effective_tokens"] == 0
              and t["teacher_calls"] == 0 and not any(effective), "CE executed auxiliary work")


def _forgetting(tasks):
    drops = sorted((100*max(0, t["diagonal_strict_correct"] - t["final_strict_correct"])/t["n_eval"]
                    for t in tasks if t["task_index"] < 37), reverse=True)
    return dict(PositiveForgetting_pp=fmean(drops), Tail4_pp=fmean(drops[:4]))


def verify_run(folder: Path, row: dict):
    """Run before promotion. The completion stamp is deliberately not required."""
    folder = Path(folder)
    _signature(folder, row)
    method, rid = row["method"], row["run_id"]
    tag = dict(origin="v6-final", **{k: row[k] for k in ("run_id", "method", "seed", "batch", "backbone", "order")})
    tasks, original = _order(row["order"])
    final = read(folder/"final_metrics.json")
    check(final["run_id"] == rid and final["final"]["segment_id"] == 37
          and {p.name for p in folder.glob("segment_[0-9]*") if p.is_dir()} == {f"segment_{i:03d}" for i in tasks}
          and (folder/"adapter/adapter_config.json").is_file()
          and (folder/"adapter/adapter_model.safetensors").stat().st_size > 0, rid+" incomplete")
    memory, fit, previous, diagonal, costs = [], [], [], [], []
    identities, peaks = {}, {}
    history = []
    for i, (name, n) in tasks.items():
        stage = folder/f"segment_{i:03d}"
        t, ev = read(stage/"train_metrics.json"), read(stage/"eval_metrics.json")
        log, audit = t["replay_log"], t["holdout_audit"]
        replay, steps = (11, 28) if i else (0, 23)
        detail = f"{rid} stage {i}"
        check(t["monitor"] == "train_holdout" and not t["holdout_in_train"] and not t["holdout_in_memory"]
              and not t["eval_split_read_for_selection"] and t["holdout_n"] == 5 and t["holdout_seed"] == 456
              and audit["fit_n"] == 45 and str(audit["original_segment_id"]) == original[i]
              and log["segment_id"] == i and log["segment_name"] == name
              and t["train.n_steps"] == t["batches"] == steps and not t["skipped_unsupervised"]
              and log["n_current"] == 45 and t["n_replay"] == log["n_replay_actual"] == replay
              and log["presentations"] == t["supervised_examples"] == 45+replay and t["optimizer"]
              and all(g["lr"] == .0002 and g["weight_decay"] == .01 for g in t["optimizer"]), detail+" budget")
        _probabilities(method, log, previous, original)
        _allocation(method, log, memory)
        check(all(s["source"] == original[s["stage"]] and s["source_name"] == tasks[s["stage"]][0]
                  for s in log["v6_slots"]), detail+" replay task mismatch")
        _supervision(method, log, t)
        fit.append(set(log["current_ids"]))
        memory.append(set(log["memory_ids"]))
        check(len(memory[i]) == 10 and len(fit[i]) == 45 and memory[i] <= fit[i], detail+" memory")
        previous = _probes(audit, identities, peaks, fit, i)
        check(0 <= t["monitor_seconds"] <= t["training_seconds"] and t["training_seconds"] > 0
              and ev["evaluation_seconds"] > 0 and ev["peak_gpu_bytes"] > 0, detail+" costs")
        costs.append(dict(**tag, task_index=i, task=name, presentations=45+replay, updates=steps,
                          rollouts=t["rollout_sampled_examples"], rollout_tokens=t["rollout_completion_tokens"],
                          teacher_calls=t["teacher_calls"], effective_js=t["opsd_effective_examples"],
                          train_sec=t["training_seconds"], monitor_sec=t["monitor_seconds"],
                          train_exclusive_sec=t["training_exclusive_seconds"],
                          train_peak_gib=t["training_peak_gpu_bytes"]/2**30,
                          monitor_peak_gib=t["monitor_peak_gpu_bytes"]/2**30,
                          eval_peak_gib=ev["evaluation_peak_gpu_bytes"]/2**30,
                          eval_sec=ev["evaluation_seconds"], peak_vram=ev["peak_gpu_bytes"]/2**30))
        if i:
            freqs = [v/replay for v in log["replay_task_counts"].values()]
            history.append((max(freqs), len(freqs), 1/sum(p*p for p in freqs)))
        correct, examples = old._predictions(folder, tasks, i)
        check(ev["coverage"] == ("diagonal" if i < 37 else "final")
              and ev["evaluated_tasks"] == len(correct), detail+" evaluation coverage")
        close(ev["current_acc"], correct[i]/n, detail+" diagonal")
        diagonal.append(correct[i])
    rows = [dict(**tag, task_index=i, task=name, n_eval=n, diagonal_strict_correct=diagonal[i],
                 final_strict_correct=correct[i], Learn=diagonal[i]/n, Acc=correct[i]/n)
            for i, (name, n) in tasks.items()]
    check(len(examples) == 1890 and correct[37] == diagonal[37], rid+" final evaluation")
    scores = dict(Acc=fmean(r["Acc"] for r in rows), Learn=fmean(r["Learn"] for r in rows),
                  Hist=fmean(r["Acc"] for r in rows[:-1]), BWT=fmean(r["Acc"]-r["Learn"] for r in rows[:-1]),
                  Token_F1=fmean(x["token_f1"] for x in examples), ROUGE_L=fmean(x["rouge_l"] for x in examples))
    for name, field in old.SCORES.items():
        close(scores[name], ev[field], rid+" final "+name)
        close(scores[name], final["final"]["eval."+field], rid+" saved "+name)
    counts = {k: sum(c[k] for c in costs) for k in (*old.COUNTS, "presentations", "updates")}
    check((counts["presentations"], counts["updates"]) == (2117, 1059), rid+" updates")
    times = {k: math.fsum(c[k] for c in costs) for k in ("train_sec", "monitor_sec", "eval_sec")}
    empty = sum(not x["raw_generated_output"].strip() for x in examples)
    run = dict(**tag, **scores, **counts, **times, stages=len(rows), replay_slots=len(history)*11,
               empty_count=empty, empty_rate=empty/len(examples), peak_vram=max(c["peak_vram"] for c in costs),
               gate_trials=0, gate_passed=0, gate_pass_rate=None,
               quality_survival=old._rate(counts["effective_js"], counts["rollouts"]),
               mean_top_share=fmean(h[0] for h in history), mean_sources=fmean(h[1] for h in history),
               mean_effective_sources=fmean(h[2] for h in history), **_forgetting(rows),
               final_predictions=len(examples), config_sha256=row["config_sha256"])
    return run, rows, costs


def collect(root: Path, assets: Path, dest: Path):
    """Rebuild all available full training cells. Ignore unpromoted partial attempts."""
    from scripts.v6_final.protocol import registration
    root, assets, dest = map(Path, (root, assets, dest))
    runs, tasks, costs = [], [], []
    order, _ = _order("B")
    check(order == old.signature(), "v6 Order B changed")
    with (REPO/"configs/v6/phase1_matrix.csv").open(newline="", encoding="utf-8") as f:
        old_cfg = {r["run_id"]: r["config_sha256"] for r in csv.DictReader(f)}
    for seed in old.SEEDS:
        for code in old.CODES:
            folder = assets/"runs/v6/phase1/runs"/f"v6_{code}_{seed}"
            run, task, _, cost = old._collect(folder, code, seed, order)
            stamp = read(folder/"v6_complete.json")
            check(stamp["git_sha"] == V6_TRAINING and stamp["config_sha256"] == old_cfg[folder.name],
                  folder.name+" v6 reference drift")
            meta = dict(batch=0, backbone="llama", order="B", origin="v6")
            runs.append(dict(**run, **meta, final_predictions=1890, config_sha256=stamp["config_sha256"],
                             **_forgetting(task)))
            tasks.extend(dict(**r, **meta) for r in task)
            costs.extend(dict(**r, **meta) for r in cost)
    revisions = set()
    for row, _, _ in registration():
        folder = root/"runs"/row["run_id"]
        marker = folder/"v6_complete.json"
        if not marker.is_file():
            continue
        stamp = read(marker)
        check(all(stamp[k] == row[k] for k in ("method", "order", "seed", "backbone", "config_sha256"))
              and stamp["exit_code"] == 0 and stamp["wall_seconds"] > 0
              and re.fullmatch("[0-9a-f]{40}", stamp["git_sha"])
              and stamp["adapter_sha256"] == sha256(folder/"adapter/adapter_model.safetensors"),
              folder.name+" invalid completion stamp")
        revisions.add(stamp["git_sha"])
        run, task, cost = verify_run(folder, row)
        runs.append(dict(**run, **{k: stamp[k] for k in ("wall_seconds", "adapter_sha256", "git_sha")}))
        tasks.extend(task)
        costs.extend(cost)
    check(len(revisions) <= 1, "mixed training revisions")
    dest.mkdir(parents=True, exist_ok=True)
    for name, records in (("runs", runs), ("tasks", tasks), ("compute_costs", costs)):
        old._csv(dest/f"{name}.csv", records)
    return runs, tasks, costs


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "assets", "dest"):
        cli.add_argument(arg, type=Path)
    runs, tasks, costs = collect(**vars(cli.parse_args()))
    print(f"Verified {len(runs)} cells including 15 v6 references, {len(tasks)} task records.")
