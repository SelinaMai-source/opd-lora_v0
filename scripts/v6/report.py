"""Validate local controlled_v6 evidence and export only aggregate measurements.

Use `python -m scripts.v6.report ROOT DEST --require-complete` after Phase 1.
No scheduler or continuation action is provided here.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean, stdev

SEEDS = (456, 42, 789)
CODES = ("C", "D", "S", "M", "Mplus")
PAIRS = (("M", "C"), ("M", "D"), ("M", "S"), ("M+", "C"),
         ("M+", "D"), ("M+", "S"), ("M+", "M"))
SCORES = {"Acc": "seen_avg_score", "Learn": "learning_accuracy", "Hist": "historical_accuracy",
          "BWT": "bwt", "Token_F1": "token_f1_mean", "ROUGE_L": "rouge_l_mean"}
COUNTS = ("rollouts", "rollout_tokens", "teacher_calls", "effective_js")
COSTS = (*COUNTS, "train_sec", "monitor_sec", "eval_sec", "peak_vram", "wall_seconds")
RELEASE = Path(__file__).resolve().parents[2] / "results/v4/acl_main/tasks.csv"


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def close(value, ref, detail):
    check(math.isclose(value, ref, abs_tol=1e-10, rel_tol=1e-12), detail)


def _finite(s):
    v = float(s)
    check(math.isfinite(v), "non-finite measurement")
    return v


def read(path):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf-8") as fh:
        return json.load(fh, parse_float=_finite, parse_constant=_finite)


def signature():
    # Only use the public Order B task identifiers and split sizes.
    with RELEASE.open(encoding="utf-8", newline="") as fh:
        tasks = {int(r["task_index"]): (r["task"], int(r["n_eval"]))
                 for r in csv.DictReader(fh) if r["run_id"] == "v4_shuffled_sddr_ce_instrdialogpp_seed456"}
    check(set(tasks) == set(range(38)) and sum(n for _, n in tasks.values()) == 1890, "Order B reference")
    return tasks


def _rate(num, den):
    return num / den if den else None


def _allocation(counts, tasks):
    return json.dumps({tasks[i][0].split("_")[0]: n for i, n in sorted(counts.items())},
                      separators=(",", ":"))


def _stage(tag, tasks, i, train, ev):
    method, rid = tag["method"], tag["run_id"]
    detail = f"{rid} stage {i}"
    log = train["replay_log"]
    replay = 11 if i else 0
    total, steps = 45 + replay, 28 if i else 23
    check(log["segment_id"] == i and log["segment_name"] == tasks[i][0]
          and train["train.n_steps"] == steps and train["supervised_examples"] == total
          and log["n_current"] == 45 and train["n_replay"] == log["n_replay_actual"] == replay
          and log["presentations"] == total and not train["skipped_unsupervised"], detail + " budget")
    check(not train["holdout_in_train"] and not train["holdout_in_memory"]
          and not train["eval_split_read_for_selection"] and train["holdout_n"] == 5
          and train["holdout_seed"] == 456, detail + " monitor leakage or size")
    check(train["lambda_opsd"] == (0. if method == "C" else .2), detail + " lambda")
    slots = log["v6_slots"]
    sources = {slot["position"]: slot["stage"] for slot in slots}
    alloc = Counter(sources.values())
    monitor = log["v6_monitor"]
    check(len(monitor) == i and {v["stage"] for v in monitor.values()} == set(range(i)),
          detail + " historical monitor coverage")
    if i:
        close(math.fsum(x["p"] for x in monitor.values()), 1, detail + " initial distribution")
    for v in monitor.values():
        check(v["m"] == 5 and 0 <= v["r"] <= v["p"] <= 1 and 0 <= v["g"] <= 1,
              detail + " invalid gate bounds")
        close(v["g"], v["r"] / v["p"] if v["p"] else 0, detail + " gate ratio")
    check([s["sha256"] for s in slots] == log["replay_example_sha256"]
          and all(s["source_name"] == tasks[s["stage"]][0]
                  and monitor[s["source"]]["stage"] == s["stage"] for s in slots), detail + " replay provenance")
    check(len(slots) == len(sources) == replay and all(
        0 <= j < total and 0 <= k < i for j, k in sources.items()), detail + " replay slots")
    check(alloc == {int(k): v for k, v in log["replay_task_counts"].items()}, detail + " replay counts")
    if i:
        check(log["sddr_tau"] == (.2 if method == "M+" else .1) and log["sddr_epsilon"] == .25,
              detail + " sampling configuration")
    if method == "M+" and i:
        check(max(alloc.values()) <= max(3, math.ceil(11 / i)), detail + " Cap3")
    eligible, selected, effective = [train[f"v6_{k}"] for k in ("eligible", "selected", "effective")]
    tokens = train["v6_rollout_tokens"]
    check(all(len(a) == total and all(type(v) is bool for v in a) for a in (eligible, selected, effective))
          and len(tokens) == total, detail + " missing masks")
    check(all(not active or j in sources for j, active in enumerate(eligible))
          and all(e <= s <= c and type(t) is int and 0 <= t <= 64 * s
                  for c, s, e, t in zip(eligible, selected, effective, tokens)), detail + " rollout masks")
    check(sum(selected) == train["rollout_sampled_examples"]
          and sum(effective) == train["opsd_effective_examples"]
          and sum(tokens) == train["rollout_completion_tokens"]
          and 0 <= train["teacher_calls"] <= sum(selected), detail + " rollout counts")
    drawn = Counter(k for j, k in sources.items() if selected[j])
    used = Counter(k for j, k in sources.items() if effective[j])
    decisions = train["v6_decisions"]
    has_gate = method in ("M", "M+")
    if method in ("C", "D"):
        check(not decisions and (not drawn if method == "C" else selected == eligible), detail + " C/D")
    else:
        candidates = defaultdict(list)
        for j, k in sorted(sources.items()):
            if eligible[j]:
                candidates[k].append(j)
        check(len(decisions) == len(candidates) and len(drawn) == sum(selected), detail + " source count")
        for d in decisions:
            j = d["representative"]
            check(j in sources and monitor[d["source"]]["stage"] == sources[j]
                  and d["g"] == monitor[d["source"]]["g"]
                  and sorted(d["candidates"]) == candidates.pop(sources[j], None)
                  and d["passed"] == selected[j], detail + " representative")
            if has_gate:
                check(0 <= d["g"] <= 1 and 0 <= d["u"] < 1
                      and d["passed"] == (d["u"] < d["g"]), detail + " stability gate")
            else:
                check(d["passed"], detail + " source-once rejected")
    gate_n, gate_yes = (len(decisions), sum(selected)) if has_gate else (0, 0)
    hhi = sum((n / replay) ** 2 for n in alloc.values()) if replay else None
    key = dict(**tag, task_index=i, task=tasks[i][0])
    diag = dict(**key, replay=replay, sources=len(alloc), top_count=max(alloc.values(), default=0),
                top_share=_rate(max(alloc.values(), default=0), replay), hhi=hhi,
                effective_sources=1 / hhi if hhi else None, eligible=sum(eligible), representatives=len(decisions),
                gate_trials=gate_n, gate_passed=gate_yes, gate_pass_rate=_rate(gate_yes, gate_n),
                sampled_sources=len(drawn), js_sources=len(used), quality_survival=_rate(sum(effective), sum(selected)),
                rollouts=sum(selected), effective_js=sum(effective), allocation=_allocation(alloc, tasks),
                sampled_allocation=_allocation(drawn, tasks), js_allocation=_allocation(used, tasks))
    check(0 <= train["monitor_seconds"] <= train["training_seconds"] and train["training_seconds"] > 0
          and ev["evaluation_seconds"] > 0 and ev["peak_gpu_bytes"] > 0, detail + " costs")
    cost = dict(**key, presentations=total, updates=steps, rollouts=sum(selected), rollout_tokens=sum(tokens),
                teacher_calls=train["teacher_calls"], effective_js=sum(effective),
                train_sec=train["training_seconds"], monitor_sec=train["monitor_seconds"],
                train_exclusive_sec=train["training_exclusive_seconds"],
                train_peak_gib=train["training_peak_gpu_bytes"] / 2**30,
                monitor_peak_gib=train["monitor_peak_gpu_bytes"] / 2**30,
                eval_peak_gib=ev["evaluation_peak_gpu_bytes"] / 2**30,
                eval_sec=ev["evaluation_seconds"], peak_vram=ev["peak_gpu_bytes"] / 2**30)
    return diag, cost



def _predictions(folder, tasks, i):
    result = read(folder / "eval_debug" / f"eval_segment_{i:03d}.json.gz")
    examples = result["examples"]
    grouped = defaultdict(list)
    for x in examples:
        grouped[x["source_segment_id"]].append(x)
    check(result["segment_id"] == i and set(grouped) == ({i} if i < 37 else set(tasks)),
          f"{folder.name} stage {i} coverage")
    correct = {}
    for k, group in grouped.items():
        name, n = tasks[k]
        check(sorted(x["source_example_idx"] for x in group) == list(range(n))
              and all(x["source_segment_name"] == name and type(x["strict_match"]) is bool for x in group),
              f"{folder.name} stage {i} incorrect evaluation rows")
        correct[k] = sum(x["strict_match"] for x in group)
    return correct, examples


def _collect(folder, code, seed, tasks):
    rid = folder.name
    stamp = read(folder / "v6_complete.json")
    weights = folder / "adapter" / "adapter_model.safetensors"
    check(stamp["wall_seconds"] > 0 and re.fullmatch("[0-9a-f]{40}", stamp["git_sha"])
          and weights.stat().st_size > 0 and hashlib.sha256(weights.read_bytes()).hexdigest() == stamp["adapter_sha256"],
          rid + " invalid completion record or LoRA hash")
    final = read(folder / "final_metrics.json")
    check(final["run_id"] == rid and final["final"]["segment_id"] == 37
          and {p.name for p in folder.glob("segment_[0-9]*") if p.is_dir()} == {f"segment_{i:03d}" for i in tasks},
          rid + " missing or unexpected stages")
    tag = dict(run_id=rid, method="M+" if code == "Mplus" else code, seed=seed)
    diagonal, diagnostics, costs = [], [], []
    for i in range(38):
        stage = folder / f"segment_{i:03d}"
        train, ev = read(stage / "train_metrics.json"), read(stage / "eval_metrics.json")
        diag, cost = _stage(tag, tasks, i, train, ev)
        diagnostics.append(diag)
        costs.append(cost)
        correct, examples = _predictions(folder, tasks, i)
        check(ev["coverage"] == ("diagonal" if i < 37 else "final")
              and ev["evaluated_tasks"] == len(correct), f"{rid} stage {i} evaluation protocol")
        close(ev["current_acc"], correct[i] / tasks[i][1], f"{rid} stage {i} learning")
        diagonal.append(correct[i])

    rows = [dict(**tag, task_index=i, task=name, n_eval=n, diagonal_strict_correct=diagonal[i],
                 final_strict_correct=correct[i], Learn=diagonal[i] / n, Acc=correct[i] / n)
            for i, (name, n) in sorted(tasks.items())]
    check(len(examples) == 1890 and correct[37] == diagonal[37], rid + " final evaluation")
    scores = dict(Acc=fmean(r["Acc"] for r in rows), Learn=fmean(r["Learn"] for r in rows),
                  Hist=fmean(r["Acc"] for r in rows[:-1]), BWT=fmean(r["Acc"] - r["Learn"] for r in rows[:-1]),
                  Token_F1=fmean(x["token_f1"] for x in examples), ROUGE_L=fmean(x["rouge_l"] for x in examples))
    for name, field in SCORES.items():
        close(scores[name], ev[field], f"{rid} final {name}")
        close(scores[name], final["final"]["eval." + field], f"{rid} saved {name}")
    empty = sum(not x["raw_generated_output"].strip() for x in examples)
    counts = {k: sum(c[k] for c in costs) for k in (*COUNTS, "presentations", "updates")}
    budget = sum(d["replay"] for d in diagnostics)
    check((counts["presentations"], counts["updates"], budget) == (2117, 1059, 407), rid + " run budget")
    times = {k: math.fsum(c[k] for c in costs) for k in ("train_sec", "monitor_sec", "eval_sec")}
    active = diagnostics[1:]
    trials = sum(d["gate_trials"] for d in active)
    passed = sum(d["gate_passed"] for d in active)
    run = dict(**tag, **scores, **counts, **times, stages=len(rows), replay_slots=budget,
               empty_count=empty, empty_rate=empty / len(examples), peak_vram=max(c["peak_vram"] for c in costs),
               gate_trials=trials, gate_passed=passed, gate_pass_rate=_rate(passed, trials),
               quality_survival=_rate(counts["effective_js"], counts["rollouts"]),
               mean_top_share=fmean(d["top_share"] for d in active),
               mean_sources=fmean(d["sources"] for d in active),
               mean_effective_sources=fmean(d["effective_sources"] for d in active),
               **{k: stamp[k] for k in ("wall_seconds", "adapter_sha256", "git_sha")})
    return run, rows, diagnostics, costs


def _stats(values):
    return {"mean": fmean(values), "sd": stdev(values) if len(values) > 1 else None}


def _pairs(runs):
    by_key = {(r["method"], r["seed"]): r for r in runs}
    rows, summary = [], {}
    for left, right in PAIRS:
        label = f"{left}-{right}"
        subset = []
        for seed in SEEDS:
            a, b = by_key.get((left, seed)), by_key.get((right, seed))
            if not a or not b:
                continue
            row = dict(pair=label, seed=seed, **{f"{k}_pp": 100 * (a[k] - b[k]) for k in SCORES},
                       **{f"delta_{k}": a[k] - b[k] for k in COSTS},
                       rollout_saving=_rate(b["rollouts"] - a["rollouts"], b["rollouts"]))
            rows.append(row)
            subset.append(row)
        if not subset:
            continue
        delta = [r["Acc_pp"] for r in subset]
        summary[label] = dict(n=len(delta), wins=sum(v > 0 for v in delta), ties=sum(v == 0 for v in delta),
                              losses=sum(v < 0 for v in delta), seeds=[r["seed"] for r in subset],
                              **{k: _stats([r[k] for r in subset]) for k in subset[0]
                                 if k not in ("pair", "seed") and all(r[k] is not None for r in subset)})
    return rows, summary


def _summarize(runs, pairs):
    methods = {}
    for method in ("C", "D", "S", "M", "M+"):
        subset = [r for r in runs if r["method"] == method]
        if not subset:
            continue
        methods[method] = dict(n=len(subset), seeds=[r["seed"] for r in subset],
                               **{k: _stats([r[k] for r in subset]) for k in (*SCORES, *COSTS, "empty_rate",
                                  "mean_top_share", "mean_sources", "mean_effective_sources")})
        for k, num, den in (("quality_survival", "effective_js", "rollouts"),
                            ("gate_pass_rate", "gate_passed", "gate_trials")):
            methods[method][k] = _rate(sum(r[num] for r in subset), sum(r[den] for r in subset))
    signals = {}
    if len(runs) == 15:
        for method in ("M", "M+"):
            deltas = {b: pairs[f"{method}-{b}"]["Acc_pp"]["mean"] for b in "CDS"}
            signals[method] = dict(mean_acc_delta_pp=deltas, at_least_ce=deltas["C"] >= 0,
                                   within_one_pp_or_better=deltas["C"] >= -1,
                                   beats_replay_only=deltas["D"] > 0, beats_source_once=deltas["S"] > 0,
                                   wins={b: pairs[f"{method}-{b}"]["wins"] for b in "CDS"})
    return dict(protocol="controlled_v6", completed=len(runs), planned=15, methods=methods, paired=pairs,
                status="manual_review" if signals else "incomplete", signals=signals, auto_continue=False,
                sum_run_wall_seconds=math.fsum(r["wall_seconds"] for r in runs))



def _table(lines, header, rows):
    lines.extend(("| " + " | ".join(header) + " |", "|---" + "|---:" * (len(header) - 1) + "|"))
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
    lines.append("")


def _report(runs, summary):
    def fmt(stats, scale=1, spec=".2f"):
        avg = format(stats["mean"] * scale, spec)
        return avg if stats["sd"] is None else f'{avg} ± {scale*stats["sd"]:.2f}'

    def ratio(value):
        return "—" if value is None else f"{value:.1%}"

    lines = ["# RRD · Phase 1", "", f"已完成 {len(runs)}/15。Llama 3.1 8B Instruct，InstrDialog++，顺序 B。"
             "本阶段结束后等待人工决定。", "",
             "C 为 SDDR + CE，D 为 Replay-only，S 为每个来源至多生成一次，M 加入稳定性门控，"
             "M+ 同时采用 τ = 0.2 与 Cap3。所有方法均在 controlled_v6 协议下重新运行。", "",
             "## 逐种子结果", "", "六项质量指标按百分数显示。Acc、Learn 和 Hist 为任务宏平均。"
             "BWT 为前 37 个任务上终局减去学习时的平均差，单位为百分点。Token F1 和 ROUGE-L 按终局样本平均。", ""]
    header = ["方法", "种子", *SCORES, "Rollouts", "有效 JS"]
    _table(lines, header, ([r["method"], r["seed"], *[f"{100*r[k]:.2f}" for k in SCORES],
                             r["rollouts"], r["effective_js"]] for r in runs))
    lines.extend(["## 均值和样本标准差", "", "仅汇总已验证的种子。只有一个种子时仅列观测值。", ""])
    _table(lines, [header[0], "n", *header[2:]],
           ([m, s["n"], *[fmt(s[k], 100) for k in SCORES], fmt(s["rollouts"]), fmt(s["effective_js"])]
            for m, s in summary["methods"].items()))
    lines.extend(["## 同种子配对", "", "左侧减去右侧，差值先用原始数计算再显示为百分点。"
                  "胜数按 Acc 计算。每个种子的采样节省比例为 1 − 左侧采样数 / 右侧采样数，分母为零时留空。", ""])
    _table(lines, ["比较", "胜数", "ΔAcc", "ΔLearn", "ΔHist", "ΔBWT", "平均采样节省"],
           ([pair, f'{s["wins"]}/{s["n"]}', *[fmt(s[k+"_pp"], 1, "+.2f") for k in ("Acc", "Learn", "Hist", "BWT")],
             ratio(s["rollout_saving"]["mean"]) if "rollout_saving" in s else "—"]
            for pair, s in summary["paired"].items()))
    lines.extend(["## 蒸馏与成本", "", "门控率按通过数 / 已抽出的代表数计算，仅 M 和 M+ 启用。"
                  "质量存活率按有效 JS 数 / 采样数计算。两种比率均先对种子求和，其他列为每次运行的均值。", ""])
    _table(lines, ["方法", "门控率", "质量存活率", "生成 token", "教师前向", "训练 s", "监控 s", "评测 s", "峰值 GiB"],
           ([m, ratio(s["gate_pass_rate"]), ratio(s["quality_survival"]),
             *[f'{s[k]["mean"]:.2f}' for k in ("rollout_tokens", "teacher_calls", "train_sec",
                                             "monitor_sec", "eval_sec", "peak_vram")]]
            for m, s in summary["methods"].items()))
    lines += ["训练耗时包含训练留出集监控，评测耗时单列。教师前向按调用次数统计。"
              "空白率按终局原始解码为空或仅含空白字符的比例计算。"
              "回放有效来源数为阶段内来源频率平方和的倒数。", "",
              "## 人工复核", ""]
    for method, info in summary["signals"].items():
        diff = info["mean_acc_delta_pp"]
        lines.append(f'- {method} 相对 C、D、S 的平均 Acc 差值依次为 '
                     + "、".join(f"{diff[k]:+.2f}" for k in "CDS") + " 个百分点。")
    if not summary["signals"]:
        lines.append("等待 15 次运行全部通过校验。")
    lines.extend(["", "相对 C 的 0 和 −1 个百分点仅用作参考。三个种子共享同一顺序。"
                  "M+ 同时改变采样温度与来源配额，两项作用无法单独识别。", "",
                  "[逐次指标](runs.csv) · [逐任务计数](tasks.csv) · [逐种子差值](paired_differences.csv) · "
                  "[回放分布](replay_diagnostics.csv) · [阶段成本](compute_costs.csv) · [人工复核数据](decision_summary.json)", ""])
    return "\n".join(lines)


def _write(path, content):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    tmp.replace(path)


def _csv(path, rows, fields=None):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=fields or tuple(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    _write(path, out.getvalue())


def generate(root: Path, dest: Path, require_complete: bool = False):
    """Only export runs with complete local evidence. Reject broken completion claims."""
    runs, tasks, diagnostics, costs = [], [], [], []
    order = signature()
    for seed in SEEDS:
        for code in CODES:
            folder = Path(root) / "runs" / f"v6_{code}_{seed}"
            if not (folder / "v6_complete.json").is_file():
                continue
            run, rows, diags, stages = _collect(folder, code, seed, order)
            runs.append(run)
            tasks.extend(rows)
            diagnostics.extend(diags)
            costs.extend(stages)
    check(runs and (not require_complete or len(runs) == 15), f"Verified {len(runs)}/15 runs")
    paired, comparisons = _pairs(runs)
    summary = _summarize(runs, comparisons)
    report = _report(runs, summary)
    payload = json.dumps(summary, indent=2, allow_nan=False, ensure_ascii=False) + "\n"
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for name, records in (("runs", runs), ("tasks", tasks), ("replay_diagnostics", diagnostics),
                          ("compute_costs", costs)):
        _csv(dest / f"{name}.csv", records)
    _csv(dest / "paired_differences.csv", paired,
         ["pair", "seed", *[k+"_pp" for k in SCORES], *["delta_"+k for k in COSTS], "rollout_saving"])
    _write(dest / "report.md", report)
    _write(dest / "decision_summary.json", payload)
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--require-complete", action="store_true")
    args = cli.parse_args()
    result = generate(args.root, args.dest, args.require_complete)
    print(f'{result["completed"]}/15 · {result["status"]}')
