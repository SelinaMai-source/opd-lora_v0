"""JRD at a single frozen training state. No model or evaluation access."""
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
import random

METHODS = ("C+", "Local", "CE-Swap", "Joint", "Random-Swap")


@lru_cache(maxsize=65536)
def key(*parts):
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def representatives(seed, stage, initial):
    groups = defaultdict(list)
    for row in initial:
        groups[row["source"]].append(row)
    reps, protected = {}, {}
    for source, rows in groups.items():
        eligible = [x["position"] for x in rows if x["eligible"]]
        if eligible:
            # Exactly the address and choice used by v6.
            reps[source] = random.Random(key("controlled_v6", seed, stage, source, "representative")).choice(eligible)
        protected[source] = reps.get(source, rows[0]["position"])
    return reps, protected


def donors(seed, stage, initial):
    reps, protected = representatives(seed, stage, initial)
    return [r for r in initial if len(reps) >= 2 and r["position"] != protected[r["source"]]]


def plan(seed, stage, method, initial, scores, external):
    """external maps donor position strings to legal external source -> memory indices."""
    if method not in METHODS or len(scores) != stage or not all(0 <= x <= 1 for x in scores.values()):
        raise ValueError("Unexpected JRD history or method")
    if len(initial) != (11 if stage else 0) or len({x["position"] for x in initial}) != len(initial):
        raise ValueError("Expected the complete fixed-position replay plan")
    if any(x["source"] not in scores or not 0 <= x["stage"] < stage or
           not 0 <= x["position"] < 56 for x in initial):
        raise ValueError("Non-historical or invalid slot")
    counts = Counter(x["source"] for x in initial)
    reps, protected = representatives(seed, stage, initial)
    def priority(src):
        return -scores[src], key("priority", seed, stage, src)
    top = sorted(reps, key=priority)[:2]
    legal = [r for r in initial if len(top) == 2 and r["position"] != protected[r["source"]]]
    def rank(r):
        src = r["source"]
        return (scores[src], -counts[src], key("donor", seed, stage, src, r["position"]))
    donor = min(legal, key=rank)["position"] if legal else None
    pool = external[str(donor)] if donor is not None else {}
    if set(pool) & set(counts) or not set(pool) <= scores.keys() or not all(pool.values()):
        raise ValueError("Invalid external candidate pool")
    best = min(pool, key=priority) if pool else None
    gain = max(0., scores[best]-scores[top[1]]) if best is not None else 0.
    opportunity = best is not None and scores[best] > scores[top[1]] + 1e-12
    exchange = opportunity and method in ("CE-Swap", "Joint", "Random-Swap")
    incoming = memory_index = None
    targets = top.copy() if method != "C+" else []
    selected = [reps[src] for src in targets]
    if exchange:
        incoming = (random.Random(key("random_swap", seed, stage)).choice(sorted(pool))
                    if method == "Random-Swap" else best)
        memory_index = random.Random(key("external", seed, stage, incoming)).choice(pool[incoming])
        if method != "CE-Swap":
            targets[1], selected[1] = incoming, donor
    return dict(representatives=reps, protected=protected, top=top, donor=donor,
                external_best=best, opportunity=opportunity, gain=gain,
                exchanged=exchange, incoming=incoming, memory_index=memory_index,
                targets=targets, selected=selected,
                actual_gain=scores[incoming]-scores[top[1]] if exchange and method != "CE-Swap" else 0.)


def validate_change(initial, final, decision, cap):
    before, after = (Counter(x["source"] for x in rows) for rows in (initial, final))
    diff = [a["position"] for a, b in zip(initial, final, strict=True) if a != b]
    expected = [decision["donor"]] if decision["exchanged"] else []
    index = {r["position"]: r for r in final}
    if (diff != expected or not before.keys() <= after.keys()
            or len(after) != len(before) + len(expected)
            or max(after.values(), default=0) > min(cap, max(before.values(), default=0))
            or any(a["position"] != b["position"] for a, b in zip(initial, final))
            or set(diff) & set(decision["protected"].values())
            or len(decision["selected"]) > min(2, len(decision["top"]))
            or any(not index[j]["eligible"] for j in decision["selected"])
            or [index[j]["source"] for j in decision["selected"]] != decision["targets"]):
        raise ValueError("Invalid JRD intervention")
    if expected and index[expected[0]]["source"] != decision["incoming"]:
        raise ValueError("The replacement was not applied")
