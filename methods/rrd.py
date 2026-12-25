"""Controlled Phase 1 replay. All decisions use the observed training history."""
from collections import defaultdict
from math import isclose
from random import Random

from methods.v31_replay import identity_hash
from methods.v4_replay import V4Replay, sddr_probabilities


def stability(rows, counts, compatible, *, tau, epsilon):
    """Evaluate the full one-answer Hamming ball using Python binary64 floats.

    The latest task is observed for the first time. Its initial best is
    initialized from that observation in every counterfactual, as in v5.
    """
    ids = [int(row["segment_id"]) for row in rows]
    if ids != list(range(len(ids))) or set(ids) != set(counts) or not set(compatible) <= set(ids):
        raise ValueError("A complete, strictly historical monitor snapshot is required")
    scores, best, drops = {}, {}, {}
    for i, row in enumerate(rows):
        h, b = row["accuracy"], row["best_historical_accuracy"]
        m = counts[i]
        if m < 1 or not (0 <= h <= 1 and 0 <= b <= 1 and isclose(h*m, round(h*m), abs_tol=1e-10)):
            raise ValueError("Invalid monitor observation")
        scores[i], best[i] = h, b
        drops[i] = max(0., b-h) if i < len(ids)-1 else 0.
        if drops[i] != row["forgetting"]:
            raise ValueError("Stale or post-update monitor peak")

    def distribution(d):
        return sddr_probabilities(ids, d, compatible, tau=tau, epsilon=epsilon)

    p = distribution(drops)
    r = p.copy()
    for j in ids:
        m = counts[j]
        correct = round(scores[j]*m)
        for hits in (correct-1, correct+1):
            if 0 <= hits <= m:
                shifted = drops.copy()
                shifted[j] = max(0., best[j]-hits/m) if j != ids[-1] else 0.
                r = list(map(min, r, distribution(shifted)))
    result = {}
    for i in ids:
        g = r[i]/p[i] if p[i] else 0.
        if not (0 <= r[i] <= p[i] <= 1 and 0 <= g <= 1):
            raise ValueError("Invalid counterfactual probability")
        result[i] = dict(accuracy=scores[i], peak=best[i], degradation=drops[i],
                         m=counts[i], compatible=i in compatible, first=i == ids[-1],
                         p=p[i], r=r[i], g=g)
    return result


def choose_rollouts(context, eligible):
    """One representative per eligible source, chosen before generation."""
    method = context["method"]
    if method not in {"C", "D", "S", "M", "M+"}:
        raise ValueError("Unknown Phase 1 method")
    flags = [False] * len(eligible)
    groups = defaultdict(list)
    for pos, (ok, src) in enumerate(zip(eligible, context["sources"], strict=True)):
        if ok:
            if src is None:
                raise ValueError("Rollout requested on current data")
            groups[src].append(pos)
    if method in ("C", "D"):
        return (flags if method == "C" else list(eligible)), []
    decisions = []
    for src, candidates in groups.items():
        key = ["controlled_v6", context["seed"], context["stage"], src]
        selected = Random(identity_hash(key + ["representative"])).choice(candidates)
        g = context["gates"][src]
        if not 0 <= g <= 1:
            raise ValueError("Invalid gate")
        u = None if method == "S" else Random(identity_hash(key + ["stability"])).random()
        flags[selected] = u is None or u < g
        decisions.append(dict(source=src, candidates=candidates, representative=selected,
                              g=g, u=u, passed=flags[selected]))
    return flags, decisions


class ControlledReplay(V4Replay):
    def __init__(self, cfg):
        super().__init__(cfg)
        self._v6_monitor_rows = []
        self._v6_original_ids = {}
        self.code = cfg["v6_method"]
        if (self.strategy != "sddr" or self.epsilon != .25
                or (self.tau, self.task_cap) != ((.2, 3) if self.code == "M+" else (.1, None))
                or self.lambda_opsd != (0. if self.code == "C" else .2)
                or (self.code != "C" and self.gate_scope != "compat_replay")):
            raise ValueError("Unexpected Phase 1 replay parameters")

    def _refresh_holdout_forgetting(self, model):
        super()._refresh_holdout_forgetting(model)
        self._v6_monitor_rows = list(self._last_audit["holdout_forgetting_by_segment"])

    def _mix_current_and_replay(self, segment, current=None):
        sid = segment.segment_id
        if set(self._v6_original_ids) != set(range(sid)) or len(self._v6_monitor_rows) != sid:
            raise ValueError("Incomplete or out-of-order history")
        self._v6_stage = sid
        history = {m.segment_id: len(self._holdouts[m.segment_id]) for m in self._memories}
        self._v6_scores = stability(self._v6_monitor_rows, history, set(self._compatible_ids_by_segment()),
                                    tau=self.tau, epsilon=self.epsilon)
        if {k: v["degradation"] for k, v in self._v6_scores.items()} != self._forgetting_by_segment:
            raise ValueError("Selection and gate have different monitor histories")
        original = str(segment.sampling_id)
        if original in [v[0] for v in self._v6_original_ids.values()]:
            raise ValueError("Repeated original task")
        self._v6_original_ids[sid] = (original, segment.segment_name)
        return super()._mix_current_and_replay(segment, current)

    def _insert_replay(self, presentation, positions, picks):
        super()._insert_replay(presentation, positions, picks)
        log = self._last_replay_log
        scores = {}
        for sid, info in self._v6_scores.items():
            if info["p"] != log["sddr_initial_probabilities"][sid]:
                raise ValueError("Initial SDDR probability mismatch")
            scores[self._v6_original_ids[sid][0]] = dict(info, stage=sid)
        sources = [None] * len(presentation)
        slots = []
        for pos, pick, sha in zip(positions, picks, log["replay_example_sha256"], strict=True):
            sid = pick.source_segment_id
            original, name = self._v6_original_ids[sid]
            sources[pos] = original
            slots.append(dict(position=pos, source=original, source_name=name, stage=sid, sha256=sha))
        log.update(v6_monitor=scores, v6_slots=slots)
        self.v6_context = dict(seed=self.protocol["seed"], stage=self._v6_stage,
                               method=self.code, sources=sources,
                               gates={src: x["g"] for src, x in scores.items()})
