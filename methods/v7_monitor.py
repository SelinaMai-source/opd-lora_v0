"""JRD training probes, keyed by anonymous identities within a fixed task order."""
from __future__ import annotations

import hashlib
import json
from statistics import fmean


def _key(sid, instruction, text):
    raw = json.dumps(["v7-probe", sid, instruction, text], ensure_ascii=False,
                     separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def observations(sid, holdouts, rows, shape):
    """Join exactly the holdout inputs scored by _eval_segment, independent of order."""
    if shape not in {"short", "generation"}:
        raise ValueError("Expected a training-reference-derived shape")
    metric = "strict_match" if shape == "short" else "token_f1"
    expected = {_key(sid, e.instruction, e.input) for e in holdouts}
    scores = {}
    for row in rows:
        key = _key(sid, row["instruction"], row["input_text"])
        if row["source_segment_id"] != sid or key in scores or key not in expected:
            raise ValueError("Unexpected, repeated or misaligned training probe")
        score = float(row[metric])
        if not 0.0 <= score <= 1.0 or (shape == "short" and score not in (0., 1.)):
            raise ValueError("Invalid training probe score")
        scores[key] = score
    if len(scores) != len(holdouts) or set(scores) != expected or not scores:
        raise ValueError("Incomplete holdout observations")
    return scores


def advance(state, probes):
    """Commit a full post-training snapshot, including the newly learned task."""
    new = len(state)
    if set(state) != set(range(new)) or set(probes) != set(range(new + 1)):
        raise ValueError("Missing or future training task in the monitor history")
    updated = {}
    for sid, row in probes.items():
        if not row or any(not 0. <= x <= 1. for x in row.values()):
            raise ValueError("Invalid training probe scores")
        old = state.get(sid)
        if old and any(scores.keys() != row.keys() for scores in old.values()):
            raise ValueError("Training probe identities changed across tasks")
        latest = dict(sorted(row.items()))
        updated[sid] = dict(baseline=old["baseline"] if old else latest.copy(),
                            previous=old["latest"] if old else latest.copy(), latest=latest)
    state.update(updated)


def contributions(state, *, instant=False):
    """Per-example losses before the next task. An initial missing lag uses baseline."""
    result = {}
    for sid, record in state.items():
        recent, prior = record["latest"], record["previous"]
        result[sid] = {key: max(0., b - (recent[key] if instant else max(recent[key], prior[key])))
                       for key, b in record["baseline"].items()}
    return result


def priorities(state):
    return {sid: fmean(scores.values()) for sid, scores in contributions(state).items()}
