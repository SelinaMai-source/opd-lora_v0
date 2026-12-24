"""Reconstruct the Order B InstrDialog++ diagnostics from nine completed runs."""

import argparse
import csv
import gzip
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path
from statistics import fmean

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from core.formatting import format_for_train
from core.normalize_answer import normalize_for_eval

from analysis.order_b.report import make_report

SEEDS = (456, 789, 42)
METHODS = ("sddr_ce", "sddr_replay")
FOCUS = ("task636", "task576", "task611", "task1607", "task298", "task766", "task1500")
STAGES = 38
LATE = range(28, STAGES)


def read(path):
    return json.loads(path.read_bytes())


def example_id(row):
    fields = [row[key] for key in ("instruction", "input", "outputs")]
    data = json.dumps(fields, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(data.encode()).hexdigest()


def load_run(directories, seed, method, stream):
    run_id = f"v4_shuffled_{method}_instrdialogpp_seed{seed}"
    # A flat directory of runs or the original queue's nested attempt layout.
    paths = [p for p in directories if p.name == run_id]
    if len(paths) != 1:
        raise ValueError(f"Expected one finished {run_id} in the run directory, found {len(paths)}")
    path = paths[0]
    final = read(path / "final_metrics.json")
    assert final["run_id"] == run_id and final["final"]["segment_id"] == STAGES - 1
    with gzip.open(path / "eval_debug/eval_segment_037.json.gz", "rt", encoding="utf-8") as f:
        records = json.load(f)["examples"]
    pred = {(r["source_segment_id"], r["source_example_idx"]): r for r in records}
    counts = read(path / "segment_037/eval_metrics.json")["extra"]["task_counts"]
    assert len(pred) == len(records) == sum(len(t["eval"]) for t in stream)
    logs, diagonal = [], []
    for i, task in enumerate(stream):
        folder = path / f"segment_{i:03d}"
        t = read(folder / "train_metrics.json")
        log = t["replay_log"]
        assert log["segment_id"] == task["segment_id"] == i
        assert log["segment_name"] == task["segment_name"]
        assert t["holdout_seed"] == 456 and t["monitor"] == "train_holdout"
        a = t["holdout_audit"]
        assert not any(a[k] for k in ("holdout_in_train", "holdout_in_memory", "eval_split_read_for_selection"))
        assert a["original_segment_id"] == task["original_segment_id"]
        assert a["fit_n"] == log["n_current"] == 45
        assert t["n_replay"] == log["n_replay"] == (11 if i else 0)
        assert not t["skipped_unsupervised"] and t["supervised_examples"] == 45 + t["n_replay"]
        logs.append(t)
        n = len(task["eval"])
        current = read(folder / "eval_metrics.json")["extra"]["task_counts"][str(i)]
        assert n == current["n"] == counts[str(i)]["n"]
        diagonal.append(current["strict_correct"] / n)
        rows = [pred[i, j] for j in range(n)]
        assert sum(r["strict_match"] for r in rows) == counts[str(i)]["strict_correct"]
        for r in rows:
            assert r["source_segment_name"] == task["segment_name"]
            if task["segment_name"].split("_")[0] in FOCUS:
                assert r["gold_outputs"] == [r["gold_output"]]
                for key, norm in (("raw_generated_output", "normalized_prediction"), ("gold_output", "normalized_gold")):
                    assert normalize_for_eval(r[key], prompt=r["formatted_infer_prompt"]) == r[norm]
                assert r["strict_match"] == (r["normalized_prediction"] == r["normalized_gold"])
    return logs, diagonal, pred


def metadata(stream, runs):
    """Recompute task shape and compatibility on fit examples only."""
    result = []
    for i, task in enumerate(stream):
        train = task["train"]
        hold = runs[456, "sddr_ce"][0][i]["holdout_audit"]["holdout_indices"]
        assert len(train) == 50 and len(set(hold)) == len(hold) == 5
        fit = [ex for j, ex in enumerate(train) if j not in hold]
        answers = [[str(s) for s in ex["outputs"] if str(s)] or [ex["output"]] for ex in fit]
        lengths = [fmean(len(s.split()) for s in refs) for refs in answers]
        shape = "short" if 2 * sum(n <= 3 for n in lengths) > len(lengths) else "generation"
        mean = sum(lengths) / len(lengths)
        compatible = []
        for j, previous in enumerate(result):
            lo, hi = sorted((mean, previous["sddr_mean_words"]))
            if shape == previous["sddr_shape"] and hi <= (2 * lo if lo else 2):
                compatible.append(j)
        for (_, method), (logs, _, _) in runs.items():
            t = logs[i]
            audit, log = t["holdout_audit"], t["replay_log"]
            assert audit["holdout_indices"] == hold
            assert audit["holdout_keys"] == [[train[j]["instruction"], train[j]["input"]] for j in hold]
            assert Counter(map(example_id, fit)) == Counter(log["current_ids"])
            assert len(log["memory_ids"]) == 10 and set(log["memory_ids"]) <= set(log["current_ids"])
            if method in METHODS:
                assert log["sddr_shape"] == shape and math.isclose(log["sddr_mean_words"], mean, abs_tol=1e-12)
                assert log["compatible_task_ids"] == compatible
        refs = [a[0] for a in answers]
        order = [refs.index(s) for s in dict.fromkeys(refs)]
        order.extend(j for j in range(len(refs)) if j not in order)
        sample = [refs[j] for j in order[:3]]
        result.append(dict(
            stage_idx=i, task_name=task["segment_name"], sddr_shape=shape,
            sddr_mean_words=runs[456, "sddr_ce"][0][i]["replay_log"]["sddr_mean_words"],
            compatible_history_count=len(compatible), sample_golds_3=json.dumps(sample, ensure_ascii=False),
        ))
    return result


def monitor_rows(seed, method, logs, names):
    previous, peaks = {}, {}
    for i, t in enumerate(logs):
        before = {int(k): v for k, v in t["replay_log"]["sddr_degradation"].items()}
        assert before == previous, (seed, method, i)
        previous = {}
        audit = t["holdout_audit"]
        observations = audit["holdout_forgetting_by_segment"]
        assert [o["segment_id"] for o in observations] == list(range(i + 1))
        values = []
        for j, obs in enumerate(observations):
            acc = obs["accuracy"]
            best = peaks.get(j, acc)
            assert 0 <= acc <= 1 and math.isclose(5 * acc, round(5 * acc))
            assert obs["best_historical_accuracy"] == best
            peaks[j] = max(best, acc)
            previous[j] = peaks[j] - acc
            assert obs["forgetting"] == previous[j]
            values.append((acc, peaks[j], previous[j], best))
        mean_old = fmean(previous[j] for j in range(i)) if i else 0
        assert math.isclose(audit["holdout_forgetting_mean"], mean_old, abs_tol=1e-12)
        values.append(tuple(map(fmean, zip(*values))))
        for j, (acc, peak, drop, best) in enumerate(values):
            aggregate = j > i
            pre = fmean(before.values()) if aggregate and before else before.get(j)
            yield dict(
                seed=seed, method=method, stage_idx=i, stage_task=names[i],
                target_task="all_seen_mean" if aggregate else names[j], monitor_acc=f"{acc:.12g}",
                peak_monitor_acc=f"{peak:.12g}", degradation_score=f"{drop:.12g}",
                target_stage_idx="" if aggregate else j, is_focus="" if aggregate else int(names[j] in FOCUS),
                best_historical_accuracy=f"{best:.12g}", selector_degradation_pre="" if pre is None else f"{pre:.12g}",
            )


def length_gate(path):
    """Only initialize the local tokenizer if log totals require disambiguation."""
    tokenizer = None

    def is_long(example):
        nonlocal tokenizer
        if tokenizer is None:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(str(path), use_fast=True, local_files_only=True)
        decisions = set()
        for answer in example["outputs"]:
            text = format_for_train(tokenizer, example["instruction"], example["input"], answer)["full_text"]
            ids = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
            decisions.add(len(ids) >= 1024)
        if len(decisions) != 1:
            raise ValueError("Cannot infer the length gate unambiguously across references")
        return decisions.pop()

    return is_long


def replay_counts(logs, method, examples, is_long):
    history = {}
    for i, t in enumerate(logs):
        log = t["replay_log"]
        assert log["strategy"] == "sddr" and log["sddr_tau"] == 0.1 and log["sddr_epsilon"] == 0.25
        eligible = set(log["compatible_task_ids"])
        sources = log["presentation_sources"]
        positions = log["replay_insertion_positions"]
        picks = log["replay_example_sha256"]
        assert positions == [j for j, x in enumerate(sources) if x != "current"]
        assert len(positions) == len(picks) == t["n_replay"]
        origin = [history[h] for h in picks]
        counts = Counter(origin)
        assert counts == {int(k): v for k, v in log["replay_task_counts"].items()}
        compatible = Counter(j for j in origin if j in eligible)
        for j, pos in zip(origin, positions):
            assert sources[pos] == ("compatible_replay" if j in eligible else "incompatible_replay")
        mask = log["opsd_eligible"]
        assert mask == [method == "sddr_replay" and v == "compatible_replay" for v in sources]
        sampled, effective = t["rollout_sampled_examples"], t["opsd_effective_examples"]
        assert 0 <= effective <= sampled <= sum(mask)
        assert sampled == t["opsd_skipped_quality"] + effective
        samples = Counter()
        if method == "sddr_replay":
            assert t["lambda_opsd"] == 0.2 and t["gate_scope"] == "compat_replay"
            assert sampled + t["opsd_skipped_scope"] + t["opsd_skipped_long"] == log["presentations"]
            if sampled == sum(mask):
                samples = compatible.copy()
            else:
                samples.update(j for h, j in zip(picks, origin) if j in eligible and not is_long(examples[j][h]))
        else:
            assert t["lambda_opsd"] == t["train.opsd"] == 0
        assert sum(samples.values()) == sampled
        yield t, counts, compatible, samples
        for key in log["memory_ids"]:
            assert history.setdefault(key, i) == i


REPLAY_COLUMNS = (
    "row_type seed method stage_idx stage_task stage_start stage_end target_task target_stage_idx "
    "n_replay n_compat_replay n_incompat_replay opsd_sampled opsd_effective opsd_skipped_scope "
    "opsd_skipped_quality opsd_skipped_long train_ce train_opsd grad_norm opsd_effective_min "
    "opsd_effective_max opsd_effective_exact top_replay_task top_replay_count top_replay_degradation_pre "
    "top_replay_initial_probability replay_task_counts target_initial_probability"
).split()


def replay_rows(series, names):
    def header(kind, seed, method, first, last):
        return dict(row_type=kind, seed=seed, method=method, stage_idx=first if first == last else "",
                    stage_task=names[first] if first == last else "", stage_start=first, stage_end=last)

    for (seed, method), stages in series.items():
        for i in LATE:
            t, counts, compatible, _ = stages[i]
            log = t["replay_log"]
            top = min(counts, key=lambda j: (-counts[j], j))
            effective = t["opsd_effective_examples"]
            n = sum(compatible.values())
            yield dict(
                **header("A_stage", seed, method, i, i),
                n_replay=t["n_replay"], n_compat_replay=n, n_incompat_replay=t["n_replay"] - n,
                opsd_sampled=t["rollout_sampled_examples"], opsd_effective=effective,
                opsd_skipped_scope=t["opsd_skipped_scope"], opsd_skipped_quality=t["opsd_skipped_quality"],
                opsd_skipped_long=t["opsd_skipped_long"], train_ce=t["train.ce"], train_opsd=t["train.opsd"],
                grad_norm=t["grad_norm"], opsd_effective_min=effective, opsd_effective_max=effective,
                opsd_effective_exact=1, top_replay_task=names[top], top_replay_count=counts[top],
                top_replay_degradation_pre=round(log["sddr_degradation"][str(top)], 10),
                top_replay_initial_probability=log["sddr_initial_probabilities"][str(top)],
                replay_task_counts=json.dumps({names[j]: counts[j] for j in sorted(counts)}, separators=(",", ":")),
            )

    focus_ids = [names.index(task) for task in FOCUS]
    for first, last in [(33, 37), (0, 37)] + [(i, i) for i in LATE]:
        kind = "B_stage" if first == last else "B_window"
        for (seed, method), stages in series.items():
            for task in (*FOCUS, "focus_7"):
                subset = focus_ids if task == "focus_7" else [names.index(task)]
                total = compat = n = lo = hi = 0
                for t, counts, compatible, samples in stages[first:last + 1]:
                    total += sum(counts[j] for j in subset)
                    compat += sum(compatible[j] for j in subset)
                    k = sum(samples[j] for j in subset)
                    n += k
                    # Bound each stage jointly on the requested subset before aggregating.
                    lo += max(0, k - t["opsd_skipped_quality"])
                    hi += min(k, t["opsd_effective_examples"])
                assert 0 <= lo <= hi <= n <= compat <= total
                row = dict(
                    **header(kind, seed, method, first, last),
                    target_task=task, target_stage_idx="" if task == "focus_7" else subset[0],
                    n_replay=total, n_compat_replay=compat, n_incompat_replay=total - compat,
                    opsd_sampled=n, opsd_effective=lo if lo == hi else "",
                    opsd_effective_min=lo, opsd_effective_max=hi, opsd_effective_exact=int(lo == hi),
                )
                if first == last and min(subset) < first:
                    p = stages[first][0]["replay_log"]["sddr_initial_probabilities"]
                    row["target_initial_probability"] = sum(p[str(j)] for j in subset if j < first)
                yield row


def compare_inputs(runs):
    matches = {}
    for seed in SEEDS:
        a, _, ce = runs[seed, METHODS[0]]
        b, _, rp = runs[seed, METHODS[1]]
        baseline = runs[seed, "r_ce"][2]
        assert ce.keys() == rp.keys() == baseline.keys()
        for key, ex in ce.items():
            for field in ("source_segment_name", "formatted_infer_prompt", "gold_outputs"):
                assert ex[field] == rp[key][field] == baseline[key][field]
        matches[seed] = 0
        for left, right in zip(a, b):
            x, y = left["replay_log"], right["replay_log"]
            for k in ("current_ids", "memory_ids", "compatible_task_ids", "replay_insertion_positions"):
                assert x[k] == y[k], (seed, k)
            matches[seed] += sum(p == q for p, q in zip(x["replay_example_sha256"], y["replay_example_sha256"]))
    return matches


def write_csv(path, rows, columns=None):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns or list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{path.name}: {len(rows)} rows")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stream", required=True, type=Path, help="Order B InstrDialog++ JSON file")
    parser.add_argument("--runs-dir", required=True, type=Path, help="Parent of the finished run directories")
    parser.add_argument("--tokenizer", required=True, type=Path, help="Local Llama 3.1 8B Instruct tokenizer")
    parser.add_argument("--output", required=True, type=Path, help="New or empty output directory")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Do not disable the consistency checks with Python optimization flags")
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("The output directory must be new or empty")
    stream = read(args.stream)["stream"]
    names = [task["segment_name"].split("_")[0] for task in stream]
    assert len(set(names)) == len(names) == STAGES
    assert tuple(names[i] for i in (1, 3, 11, 13, 28, 32, 34)) == FOCUS
    directories = [p.parent for p in args.runs_dir.rglob("final_metrics.json")]
    runs = {(s, m): load_run(directories, s, m, stream) for s in SEEDS for m in (*METHODS, "r_ce")}
    matches = compare_inputs(runs)
    profiles = metadata(stream, runs)
    examples = [{example_id(ex): ex for ex in task["train"]} for task in stream]
    is_long = length_gate(args.tokenizer)
    series, monitor = {}, []
    for seed in SEEDS:
        for method in METHODS:
            logs = runs[seed, method][0]
            monitor.extend(monitor_rows(seed, method, logs, names))
            series[seed, method] = list(replay_counts(logs, method, examples, is_long))
    replay = list(replay_rows(series, names))
    report = make_report(stream, runs, names, matches, replay, SEEDS, METHODS, FOCUS)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "stage_task_metadata.csv", profiles)
    write_csv(args.output / "monitor_trajectory.csv", monitor)
    write_csv(args.output / "late_stage_replay_opsd.csv", replay, REPLAY_COLUMNS)
    (args.output / "error_cases.md").write_text(report, encoding="utf-8")
    print("Shared replay draws by seed:", matches)


if __name__ == "__main__":
    main()
