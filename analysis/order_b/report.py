"""Render paired terminal errors, monitor changes and source-level replay bounds."""

import html
import random
import re
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
from statistics import fmean

from core.normalize_answer import normalize_for_eval as normalize

RAW = "raw_generated_output"
NORM = "normalized_prediction"
TYPES = ("empty", "contains_gold_or_verbose", "other_valid_task_label", "late_task_format_leak", "other")


def table(header, rows):
    def clean(value):
        text = html.escape(str(value), quote=False).strip()
        return text.replace("|", "&#124;").replace("\r", "").replace("\n", " ↵ ")

    def row(values):
        return "| " + " | ".join(map(clean, values)) + " |"

    return "\n".join([row(header), row(["---"] * len(header)), *map(row, rows)])


def classify(task, case, vocab):
    """Labels are mutually exclusive. Classify the Replay output only."""
    _, ce, replay, _ = case
    raw, answer = replay[RAW].strip(), replay[NORM]
    if not raw:
        return "empty"
    if task in {"task611", "task1607", "task298", "task766", "task1500"} and answer in vocab[task]:
        return "other_valid_task_label"
    option = answer in {"a", "b", "c", "d"} and task not in {"task611", "task636"}
    if option or answer == "none" or answer.startswith("to ") or (raw == raw.lower() and answer in vocab["task306"]):
        return "late_task_format_leak"
    if re.search(r"(?<!\w)" + re.escape(ce["normalized_gold"]) + r"(?!\w)", answer) or len(raw.split()) > 3:
        return "contains_gold_or_verbose"
    return "other"


def length_mean(texts):
    if not texts:
        return "—"
    mean = Decimal(sum(len(t.split()) for t in texts)) / len(texts)
    return str(mean.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def error_analysis(out, stream, runs, names, seeds, methods, focus):
    vocab = {name: {normalize(ref) for k in ("train", "eval") for e in task[k] for ref in e["outputs"]}
             for name, task in zip(names, stream)}
    cases, errors, net, breakdown = {}, {}, [], []
    reverse, total, closed = 0, Counter(), Counter()
    words = [[], [], []]
    below = []
    for i, name in enumerate(names):
        pairs = [(seed, *(runs[seed, m][2][i, j] for m in (*methods, "r_ce")))
                 for seed in seeds for j in range(len(stream[i]["eval"]))]
        a, b = [sum(row[k]["strict_match"] for row in pairs) for k in (1, 2)]
        delta = (b - a) * 100 / len(pairs)
        if delta < -25:
            below.append(name)
        if name not in focus:
            continue
        assert len(pairs) == 150
        cases[name] = pairs
        subset = [row for row in pairs if row[1]["strict_match"] and not row[2]["strict_match"]]
        errors[name] = subset
        backward = sum(not c["strict_match"] and r["strict_match"] for _, c, r, _ in pairs)
        reverse += backward
        forward = Counter(row[0] for row in subset)
        net.append([name, a, b, " / ".join(str(forward[s]) for s in seeds), len(subset), backward, f"{delta:+.2f}"])
        counts = Counter(classify(name, row, vocab) for row in subset)
        total.update(counts)
        if name in focus[2:]:
            closed.update(counts)
        texts = [[row[k][key] for row in subset] for k, key in ((1, "gold_output"), (1, RAW), (2, RAW))]
        breakdown.append([name, len(subset), *map(length_mean, texts), *(counts[k] for k in TYPES)])
        for dst, values in zip(words, texts):
            dst.extend(values)
    n = total.total()
    distinct = sum(len({row[1]["source_example_idx"] for row in rows}) for rows in errors.values())
    contribution = (reverse - n) / 150 / len(names) * 100
    out.append(
        f"These seven tasks were selected post hoc from the published comparison. In the input runs, "
        f"the tasks with a mean final drop exceeding 25 percentage points are {', '.join(below) or 'none'}. "
        f"Across the seven fixed tasks there are {n} seed–example pairs correct only under CE, "
        f"covering {distinct} distinct task–example pairs. Another {reverse} are correct only under Replay. "
        f"Their combined contribution to the 38-task macro difference is **{contribution:+.2f} pp**."
    )
    out.append(table(["Task", "CE / 150", "Replay / 150", "CE only (456 / 789 / 42)", "CE only", "Replay only",
                      "ΔAcc (pp)"], net))
    out.append("## Errors where only CE is correct")
    flips = closed["other_valid_task_label"]
    out.append(
        f"Among the five closed-set tasks, **{flips} of {closed.total()}** errors are other valid labels. "
        "Lengths are mean whitespace-delimited word counts in the original strings. Totals weight errors equally."
    )
    breakdown.append(["All", n, *map(length_mean, words), *(total[k] for k in TYPES)])
    out.append(table(["Task", "n", "gold_words", "sddr_ce_words", "sddr_replay_words", *TYPES], breakdown))
    out.append("""The first matching rule wins.

1. `empty` covers empty and whitespace-only raw output.
2. `other_valid_task_label` is a different normalized reference label observed in training or evaluation for task611, task1607, task298, task766 or task1500. This takes precedence over a substring match.
3. `late_task_format_leak` flags possible overlap with the final three task formats. It covers a single letter a–d except on task611 and task636, a lowercase answer matching a task306 reference, or `none` or a phrase starting with “to ” as on task294. Such matches can arise independently and do not establish transfer.
4. `contains_gold_or_verbose` covers the normalized gold at word boundaries or a prediction over three words. This metric also counts short responses to long-answer tasks.
5. `other` covers all remaining cases, including the `-1` placeholder on task636.""")
    out.append("### Most frequent normalized Replay answer across all 50 evaluation inputs")
    modes = []
    for name in focus[2:]:
        row = [name]
        for seed in seeds:
            value, k = Counter(p[NORM] for s, _, p, _ in cases[name] if s == seed).most_common(1)[0]
            row.append(f"{value} ({k}/50)")
        modes.append(row)
    out.append(table(["Task", *seeds], modes))
    dialogue = errors["task576"]
    copied = [sum(row[k][NORM] in {normalize(line) for line in row[k]["input_text"].splitlines()}
                  for row in dialogue) for k in (1, 2)]
    shorter = sum(len(p[RAW].split()) < len(c["gold_output"].split()) for _, c, p, _ in dialogue)
    placeholder = sum(p[RAW] == "-1" for _, _, p, _ in errors["task636"])
    out.append(
        f"On task576, CE matched a full dialogue line after normalization in {copied[0]}/{len(dialogue)} cases "
        f"and Replay in {copied[1]}/{len(dialogue)}. Replay was shorter than the gold in {shorter}. "
        f"On task636, which asks for sorted unique letters, {placeholder}/{len(errors['task636'])} "
        "Replay answers were `-1`."
    )
    return errors


def monitors(out, stream, runs, names, seeds, methods, focus, errors):
    ids = [names.index(t) for t in focus]

    def score(seed_group, method, stage, targets):
        return 100 * fmean(
            runs[s, method][0][stage]["holdout_audit"]["holdout_forgetting_by_segment"][j]["accuracy"]
            for s in seed_group for j in targets
        )

    out.append("## End-of-stage monitor accuracy")
    out.append(
        "Each cell reports CE / Replay in percent, averaged over three seeds. The same five training examples "
        "per task are held out for every run. Official evaluations occur at acquisition and at the end of "
        "training. Monitor changes cannot identify the exact stage of an official accuracy drop."
    )
    rows = []
    for name, subset in [*((names[j], [j]) for j in ids), ("Seven-task mean", ids)]:
        digits = 1 if len(subset) == 1 else 2
        cells = [" / ".join(f"{score(seeds, m, i, subset):.{digits}f}" for m in methods) for i in range(34, 38)]
        rows.append([name, *cells])
    out.append(table(["Task", *(f"{i} · {names[i]}" for i in range(34, 38))], rows))
    rows = []
    for group, subset in (("Seven selected", ids), ("All previous", range(37))):
        for m in methods:
            a, b = (score(seeds, m, i, subset) for i in (36, 37))
            rows.append([group, m, f"{a:.2f}", f"{b:.2f}", f"{b - a:+.2f}"])
    out.append(table(["Fixed task set", "Method", "Stage 36 (%)", "Stage 37 (%)", "Change (pp)"], rows))

    out.append("### Monitor coverage and official scores")
    coverage = []
    for name in focus[2:]:
        j = names.index(name)
        hold = runs[456, methods[0]][0][j]["holdout_audit"]["holdout_indices"]
        labels = Counter(stream[j]["train"][h]["output"] for h in hold)
        missing = Counter(t["output"] for t in stream[j]["eval"] if t["output"] not in labels)
        missed = sum(c["gold_output"] in missing for _, c, _, _ in errors[name])
        if name == "task766":
            assert labels == {"accepted": 5} and missing == {"rejected": 50}

        def fmt(counts):
            return ", ".join(f"{k} × {v}" for k, v in counts.most_common()) or "—"

        coverage.append([name, fmt(labels), fmt(missing), f"{missed}/{len(errors[name])}"])
    out.append(table(["Task", "Five monitor labels", "Evaluation labels absent from monitor",
                      "CE-only cases with absent label"], coverage))
    out.append(
        "All 50 evaluation references for task766 are `rejected`. All five monitor references are `accepted`. "
        "A perfect monitor score can therefore coexist with poor recall on the evaluation class."
    )
    scores = []
    for name in focus:
        j = names.index(name)
        row = [name]
        for method in methods:
            diagonal = fmean(runs[s, method][1][j] for s in seeds)
            final = fmean(runs[s, method][2][j, i]["strict_match"] for s in seeds for i in range(50))
            row.append(f"{100 * diagonal:.2f} → {100 * final:.2f}")
        scores.append(row)
    out.append(table(["Task", "CE at acquisition → final (%)", "Replay at acquisition → final (%)"], scores))
    return {(s, m): score([s], m, 37, ids) - score([s], m, 36, ids) for s in seeds for m in methods}


def replay_summary(out, replay, seeds, methods, focus, changes, matches):
    out.append("## Final-stage replay allocation")
    out.append(
        "Each row covers 11 draws at stage 37 (task294). Initial probabilities precede sampling and can "
        "change as memory pools are exhausted. Ties for most frequent source favor the earlier task."
    )
    rows = []
    for seed in seeds:
        for method in methods:
            last = [r for r in replay if r["stage_idx"] == 37 and r["seed"] == seed and r["method"] == method]
            a, = [r for r in last if r["row_type"] == "A_stage"]
            b, = [r for r in last if r.get("target_task") == "focus_7"]
            rows.append([seed, method, f"{a['top_replay_task']} ({a['top_replay_count']})",
                         a["top_replay_degradation_pre"], f"{a['top_replay_initial_probability']:.2%}",
                         f"{b['target_initial_probability']:.2%}", b["n_replay"], a["opsd_effective"],
                         f"{changes[seed, method]:+.2f}"])
    out.append(table(["Seed", "Method", "Top source (draws)", "Initial degradation", "Top source probability",
                      "Seven-task probability", "Seven-task draws", "Effective OPSD, all", "Seven-task Δ (pp)"], rows))
    out.append(
        "Zero draws for the seven tasks preclude direct OPSD on those tasks at that stage. Interference "
        "from other tasks, earlier distillation and stream order may still matter. With a five-example "
        "monitor and a fixed prior peak, missing one more answer can add 0.2 to degradation. At τ = 0.1 "
        "that multiplies the unnormalized softmax weight by exp(2) ≈ 7.39. The selector also mixes in a "
        "0.25 uniform component when compatible tasks exist."
    )
    out.append("### Replay counts and effective distillation")
    out.append(
        "Counts pool seeds. Replay draws are CE / Replay. Sampled and effective counts refer to Replay alone. "
        "Late stages are 33–37 and the full stream is 0–37."
    )
    rows = []
    for task in (*focus, "focus_7"):
        row = [task]
        for first in (33, 0):
            subset = [r for r in replay if r["row_type"] == "B_window" and r["stage_start"] == first
                      and r["target_task"] == task]

            def count(key, method=methods[1]):
                return sum(r[key] for r in subset if r["method"] == method)

            lo, hi = count("opsd_effective_min"), count("opsd_effective_max")
            row.extend([" / ".join(str(count("n_replay", m)) for m in methods), count("opsd_sampled"),
                        lo if lo == hi else f"{lo}–{hi}"])
        rows.append(row)
    out.append(table(["Task", "Late draws", "Sampled", "Effective", "All draws", "Sampled", "Effective"], rows))
    out.append(
        "Order B logs record stage-level quality rejections without per-example decisions. For a subset "
        "with k sampled rollouts, Q total rejections and E total effective rollouts at that stage, its "
        "effective count lies between `max(0, k − Q)` and `min(k, E)`. Bounds are summed over stages and "
        "seeds. The joint row bounds the seven tasks together. These ranges describe what the logs permit "
        "and carry no confidence level."
    )
    shared = ", ".join(f"{s} ({matches[s]}/407)" for s in seeds)
    out.append(
        f"Current examples, memory and insertion positions match across CE and Replay. Identical replay "
        f"examples by seed and position were {shared}. The comparison measures complete training policies. "
        "It cannot isolate the gate under a fixed replay trajectory. These runs lack gradient cosine diagnostics."
    )


def make_report(stream, runs, names, matches, replay, seeds, methods, focus):
    out = [
        "# Order B · InstrDialog++ paired errors and late replay",
        "Llama 3.1 8B Instruct, seeds 456, 789 and 42. CE denotes `sddr_ce` and Replay denotes `sddr_replay`. "
        "Differences use Replay minus CE. Stage indices start at zero.",
        "[Stage metadata](stage_task_metadata.csv) · [Monitor trajectory](monitor_trajectory.csv) · "
        "[Replay and OPSD](late_stage_replay_opsd.csv) · [Sampled predictions](#sampled-predictions)",
        "## Paired final scores",
        "Within each seed, all final predictions were paired by task and evaluation index, checking prompts "
        "and reference answers across both methods and `r_ce`. Each selected task has 50 single-reference "
        "inputs. The normalized strict matches were checked against the logged scores.",
    ]
    errors = error_analysis(out, stream, runs, names, seeds, methods, focus)
    changes = monitors(out, stream, runs, names, seeds, methods, focus, errors)
    replay_summary(out, replay, seeds, methods, focus, changes, matches)
    out.append("## Sampled predictions")
    out.append(
        "Up to two cases per task and seed were drawn without replacement from the CE-only successes. "
        "Python `random.Random(42).sample` processes tasks and seeds in display order and candidates in "
        "ascending evaluation index order. Indices start at zero. Line breaks display as ↵."
    )
    rng = random.Random(42)
    for name in ("task766", "task1500", "task576", "task298"):
        examples = []
        for seed in seeds:
            rows = [r for r in errors[name] if r[0] == seed]
            for s, ce, rp, base in rng.sample(rows, min(2, len(rows))):
                examples.append([name, s, ce["source_example_idx"], ce["gold_output"], ce[RAW], rp[RAW], base[RAW]])
        out.append("### " + name)
        out.append(table(["task", "seed", "idx", "gold", "pred_sddr_ce", "pred_sddr_replay", "pred_r_ce"], examples))
    return "\n\n".join(out) + "\n"
