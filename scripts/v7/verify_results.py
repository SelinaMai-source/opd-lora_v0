"""Recompute v7 decisions from public task counts and optionally from all private predictions.

    python -B -m scripts.v7.verify_results
    python -B -m scripts.v7.verify_results --root PRIVATE_DIR --dest PUBLIC_DIR
"""
import argparse
import math
import tempfile
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from scripts.v7 import report as r


def _parse(key, value):
    if key in {"run_id", "task", "source_task", "method", "config_sha256", "git_sha",
               "adapter_sha256", "reason", "mode"} or key.endswith("allocation"):
        return value
    if value == "":
        return None
    if value in {"True", "False"}:
        return value == "True"
    try:
        return int(value)
    except ValueError:
        v = float(value)
        r.check(math.isfinite(v), key+" had non-finite value")
        return v


def _load(dest, name):
    data = [{k: _parse(k, v) for k, v in row.items()} for row in r._rows(dest/(name+".csv"))]
    by_id = defaultdict(list)
    for row in data:
        by_id[row["run_id"]].append(row)
    return data, by_id


def _equal(actual, expected):
    for p in expected.iterdir():
        if p.is_file():
            r.check((actual/p.name).read_bytes() == p.read_bytes(), f"Reproduction mismatch in {p.name}")


def verify(dest, root=None, require_complete=True):
    dest = Path(dest)
    runs, cells = _load(dest, "runs")
    tasks, by_task = _load(dest, "tasks")
    replay, by_replay = _load(dest, "replay_diagnostics")
    costs, by_cost = _load(dest, "compute_costs")
    events, by_event = _load(dest, "fallback_diagnostics")
    order, matrix = r.signature(), r._manifest()
    r.check(len(runs) == len(cells) and set(cells) == set(by_task) == set(by_replay) == set(by_cost)
            and set(by_event) <= set(cells), "unexpected cell")
    for row in runs:
        rid = row["run_id"]
        r.check(rid == r.run_id(row["method"], row["seed"]) and matrix[rid] == row["config_sha256"],
                rid+" registration")
        for entries in (by_task[rid], by_replay[rid], by_cost[rid], by_event[rid]):
            r.check(all(e["method"] == row["method"] and e["seed"] == row["seed"]
                        and e["task"] == order[e["task_index"]][0] for e in entries), rid+" provenance")
        r.check(all([e["task_index"] for e in group] == list(range(38))
                    for group in (by_task[rid], by_replay[rid], by_cost[rid])), rid+" stages")
        r.check(all(order[e["task_index"]][1] == e["n_eval"] for e in by_task[rid]), rid+" eval sizes")
        r.check(by_task[rid][-1]["Learn"] == by_task[rid][-1]["Acc"], rid+" last diagonal")
        scores = r.task_scores(by_task[rid])
        for k in scores:
            r.close(row[k], scores[k], rid+" "+k)
        for k in (*r.COUNTS, "presentations", "updates", *r.TIMES):
            r.close(row[k], math.fsum(c[k] for c in by_cost[rid]), rid+" "+k)
        r.close(row["peak_vram"], max(c["peak_vram"] for c in by_cost[rid]), rid+" memory")
        r.close(row["empty_rate"], row["empty_count"]/1890, rid+" empty rate")
        r.check(row["rollouts"] == row["attempted_rollouts"] == len(by_event[rid])
                and row["rollout_tokens"] == row["generated_tokens"]
                and row["effective_js"] == row["effective_js_rows"]
                and all(row[k] == v for k, v in r.SIZES.items()), rid+" compute mismatch")
        for k, event in (("generated_tokens", "generated_tokens"), ("teacher_tokens", "teacher_tokens"),
                         ("effective_js_tokens", "js_tokens"), ("quality_pass", "quality_pass")):
            r.check(row[k] == sum(e[event] for e in by_event[rid]), rid+" "+k)
        for mode, col in (("student", "student_prefix_js"), ("gold", "gold_prefix_js"), ("skip", "skipped_js")):
            r.check(row[col] == sum(e["mode"] == mode for e in by_event[rid]), rid+" "+col)
        hist = by_replay[rid][1:]
        r.check(sum(d["exchanged"] for d in hist) == row["exchange_count"]
                and sum(d["replay"] for d in hist) == 407, rid+" replay")
        for k, key in (("exchange_rate", "exchanged"), ("opportunity_rate", "opportunity"),
                       ("mean_priority_gain", "priority_gain"), ("mean_actual_gain", "actual_gain"),
                       ("mean_effective_sources", "effective_sources")):
            r.close(row[k], fmean(d[key] for d in hist), rid+" "+k)
        if row["method"] == "C+":
            r.check(not any(row[k] for k in r.COUNTS), "CE control performed distillation")
        if row["method"] in ("C+", "Local"):
            r.check(not row["exchange_count"], "non-swapping control exchanged replay")
        for step, (d, c) in enumerate(zip(by_replay[rid], by_cost[rid])):
            r.check(d["replay"] == (11 if step else 0) and c["updates"] == (28 if step else 23)
                    and c["presentations"] == 45+d["replay"]
                    and d["effective_js"] == c["effective_js_rows"] <= d["rollouts"]
                    and d["rollouts"] == c["attempted_rollouts"] <= min(2, step),
                    rid+f" stage {step} budget")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        result = r._exports(tmp/"public", runs, tasks, replay, costs, events, require_complete)
        _equal(dest, tmp/"public")
        if root is not None:
            r.generate(Path(root), tmp/"from_private", require_complete)
            _equal(dest, tmp/"from_private")
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dest", type=Path, default=r.REPO/"results/v7/phase1")
    cli.add_argument("--root", type=Path, help="Private completed runs for raw output checks")
    cli.add_argument("--partial", action="store_true")
    args = cli.parse_args()
    result = verify(args.dest, args.root, not args.partial)
    print(f'Verified {result["completed"]} runs, {38*result["completed"]} stages. '
          f'Core decision {result["decision"]}.')
