"""Single generation and two aligned continuation choices for controlled v7.

These helpers run after CE reference selection and before the common paired
forward. They use only the training example and the single sampled response.
"""
from __future__ import annotations

from methods.opsd import rollout_gate


def trim_continuation(ids, eos, cap, *, complete=False):
    """Keep the first EOS, with no room reserved for it on a truncated answer."""
    if not 0 < cap <= 64:
        raise ValueError("Expected 1 to 64 prediction positions")
    ids = list(ids[:cap])
    if eos in ids:
        return ids[:ids.index(eos)+1]
    if complete and ids and len(ids) < cap:
        ids.append(eos)
    return ids


def gold_continuation(row, tokenizer, cap):
    """Use the actual assistant suffix of the same CE rendering, including EOT."""
    enc = row["enc"]
    eos = int(tokenizer.eos_token_id)
    # Eligible CE inputs are strictly shorter than 1024 and fit the model window.
    if hasattr(enc, "manual_prompt_len"):
        ids = enc.full_ids[enc.manual_prompt_len:]
    else:  # Simple encoders without chat-template metadata
        ids = tokenizer(row["ce_gold"], add_special_tokens=False)["input_ids"]
    return trim_continuation(ids, eos, cap, complete=True)


def prefix_difference(student, gold, eos):
    """Compare *histories* at paired prediction positions. k is one-based.

    A different token at k affects predictions starting at k+1. Positions
    beyond the shorter sequence have no partner and are reported separately.
    """
    n, m = len(student), len(gold)
    shared = min(n, m)
    first = next((k for k, (a, b) in enumerate(zip(student, gold), 1) if a != b),
                 shared + 1 if n != m else None)
    same = min(first, shared) if first is not None else shared
    changed_eos = sum(x == eos for x in gold[same:shared])
    changed_non_eos = shared - same - changed_eos
    return dict(generated_tokens=n, gold_tokens=m, first_difference=first,
                same_history=same, changed_non_eos=changed_non_eos, changed_eos=changed_eos,
                eos_only=bool(changed_eos and not changed_non_eos),
                gold_extra=max(0, m-n), student_extra=max(0, n-m),
                single_token=sum(x != eos for x in gold) == 1,
                gold_extra_non_eos=sum(x != eos for x in gold[shared:]),
                student_extra_non_eos=sum(x != eos for x in student[shared:]))


def select_prefixes(rows, rollouts, tokenizer, cap, nearest, metrics):
    """Choose each row's path independently. Rejections consume the sole attempt."""
    chosen_rows, prefixes = [], []
    eos = int(tokenizer.eos_token_id)
    for row, sampled in zip(rows, rollouts, strict=True):
        i = row["presentation_index"]
        student = trim_continuation(sampled, eos, cap)
        if list(sampled) != student:
            raise ValueError("Untrimmed student rollout")
        gold = gold_continuation(row, tokenizer, cap)
        pred = tokenizer.decode(student, skip_special_tokens=True) if student else ""
        candidate, f1 = nearest(pred, [g for g in row["golds"] if g.strip()])
        ok = bool(student and rollout_gate(pred, candidate, f1, 4.0))
        row["teacher_gold"] = row["ce_gold"]
        reason = ""
        if not gold or gold[0] == eos:
            reason = "no_gold_content"
        mode = "skip" if reason else ("student" if ok else "gold")
        detail = dict(position=i, mode=mode, quality_pass=ok, reason=reason,
                      js_tokens=0, teacher_tokens=0, **prefix_difference(student, gold, eos))
        metrics["v7_prefixes"].append(detail)
        metrics["v7_rollout_tokens"][i] = len(student)
        if reason:
            continue
        row["prefix_record"] = detail
        chosen_rows.append(row)
        prefixes.append(student if ok else gold)
    return chosen_rows, prefixes


def record_forward(metrics, rows, continuations, step):
    lengths = step["v7_teacher_lengths"]
    if len(rows) != step["rollout_count"] or sum(map(len, continuations)) != step["rollout_token_total"]:
        raise RuntimeError("Distillation batch lost a continuation")
    metrics["teacher_calls"] += 1
    for row, ids, length in zip(rows, continuations, lengths, strict=True):
        metrics["v7_effective"][row["presentation_index"]] = True
        row["prefix_record"].update(js_tokens=len(ids), teacher_tokens=length)


def summarize(metrics):
    records = metrics["v7_prefixes"]
    attempted = len(records)
    passed = sum(r["quality_pass"] for r in records)
    fallback = sum(r["mode"] == "gold" for r in records)
    student = sum(r["mode"] == "student" for r in records)
    metrics.update(
        attempted_rollouts=attempted, generated_tokens=sum(r["generated_tokens"] for r in records),
        quality_pass=passed, quality_reject=attempted-passed, student_prefix_js=student,
        gold_prefix_js=fallback, effective_js_rows=student+fallback,
        effective_js_tokens=sum(r["js_tokens"] for r in records),
        teacher_tokens=sum(r["teacher_tokens"] for r in records),
        student_extra_forward=metrics["teacher_calls"], skipped_js=attempted-student-fallback,
        fallback_rate=fallback/attempted if attempted else None,
    )
    if not (attempted == sum(metrics["v7_selected"]) == metrics["rollout_sampled_examples"]
            and metrics["generated_tokens"] == metrics["rollout_completion_tokens"]
            and metrics["effective_js_tokens"] == metrics["opsd_effective_tokens"]
            and student+fallback == sum(metrics["v7_effective"]) == metrics["opsd_effective_examples"]):
        raise RuntimeError("Inconsistent controlled_v7 counters")
