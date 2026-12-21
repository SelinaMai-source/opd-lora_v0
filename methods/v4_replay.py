"""Fixed56 v4. Replay selection and eligibility are separate decisions."""
from __future__ import annotations

import math

from baselines.basic_baselines.ce_opsd.method import _example_golds
from baselines.basic_baselines.ce_opsd_replay.method import (
    ReplayPick, SegmentMemory, _pick_diverse_k,
)
from methods.v31_replay import V31Replay


def sddr_probabilities(task_ids, degradation, compatible, *, tau, epsilon):
    """Mix at task level. Re-normalize over tasks with remaining examples."""
    if not math.isfinite(tau) or tau <= 0 or not 0 <= epsilon <= 1:
        raise ValueError("SDDR requires a finite positive tau and epsilon in [0,1]")
    if not task_ids:
        return []
    drops = [float(degradation.get(sid, 0.0)) for sid in task_ids]
    if not all(math.isfinite(d) and d >= 0 for d in drops):
        raise ValueError("Invalid held-out training degradation")
    peak = max(drops)
    weights = [math.exp((d - peak) / tau) for d in drops]
    total = sum(weights)
    count = sum(sid in compatible for sid in task_ids)
    # With no compatible source, use all mass for degradation.
    uniform = epsilon / count if count else 0.0
    soft = 1.0 - epsilon if count else 1.0
    return [soft * w / total + (uniform if sid in compatible else 0.0)
            for sid, w in zip(task_ids, weights)]


class V4Replay(V31Replay):
    """R/U use v3 selectors. SDDR uses training references and monitors only."""

    _unified_strategies = V31Replay._unified_strategies | {"sddr"}
    _strategies = {"fixed_random": "random", "fixed_compat_uniform": "compat_uniform",
                   "fixed_sddr": "sddr"}

    def __init__(self, cfg):
        protocol = cfg["v31"]
        if protocol["version"] != "v4" or protocol["policy"] not in self._strategies:
            raise ValueError("Expected v4 with Fixed56 R, U or SDDR")
        replay = dict(cfg["replay"], strategy=self._strategies[protocol["policy"]])
        super().__init__({**cfg, "replay": replay})
        self.tau = float(replay.get("sddr_tau", 0.1))
        self.epsilon = float(replay.get("sddr_epsilon", 0.25))
        sddr_probabilities([], {}, set(), tau=self.tau, epsilon=self.epsilon)
        if self.teacher_proto_mode != "none" or self.protocol["perturbation"]:
            raise ValueError("v4 requires no teacher prototypes or replacement")

    def _refresh_holdout_forgetting(self, model):
        batch_size = int(self.cfg.get("eval", {}).get("eval_batch_size", 1))
        if batch_size > 1:
            from core.v4_evaluate import BatchedEvalModel
            model = BatchedEvalModel(model, batch_size=batch_size)
        super()._refresh_holdout_forgetting(model)

    def _instruction_embedding(self, model, lora, instruction):
        # None of the three selectors use a prototype.
        return []

    def _candidate_cosine_rows(self):
        return []

    def _build_memory(self, segment, model, lora, source_examples=None):
        # Use a common, train-only source label for the three mechanism probes.
        # Random replay still draws uniformly and distils without a scope gate.
        probe = self.strategy == "random" and self.cfg.get("opsd", {}).get("log_diagnostics")
        if self.strategy != "sddr" and not probe:
            return super()._build_memory(segment, model, lora, source_examples)
        if not source_examples:
            raise ValueError("SDDR requires non-empty fit examples")
        # Give each input equal weight, regardless of its number of references.
        # The legacy format field holds only a reference-derived output shape.
        lengths = []
        for ex in source_examples:
            golds = _example_golds(ex)
            lengths.append(sum(len(g.split()) for g in golds) / len(golds))
        shape = "short" if 2 * sum(n <= 3 for n in lengths) > len(lengths) else "generation"
        return SegmentMemory(
            segment_id=segment.segment_id, instruction=source_examples[0].instruction,
            task_score_type=shape, mean_gold_len=sum(lengths) / len(lengths), embedding=[],
            examples=_pick_diverse_k(source_examples, self.buffer_k,
                                     rng=self.stage_rng(segment.sampling_id, "memory")),
        )

    def _memory_of(self, ex):
        # Equal strings in different tasks must not swap source labels.
        return next((mem for mem in self._memories if any(e is ex for e in mem.examples)), None)

    def _select_sddr_replay(self, n, *, rng):
        pools = {mem.segment_id: list(mem.examples) for mem in self._memories if mem.examples}
        compatible = set(self._compatible_ids_by_segment())
        picks = []
        while pools and len(picks) < n:
            ids = list(pools)
            probs = sddr_probabilities(ids, self._forgetting_by_segment, compatible,
                                       tau=self.tau, epsilon=self.epsilon)
            sid = rng.choices(ids, weights=probs, k=1)[0]
            ex = pools[sid].pop(rng.randrange(len(pools[sid])))
            picks.append(ReplayPick(ex, "sddr", sid, ex.instruction, ex.input))
            if not pools[sid]:
                del pools[sid]
        # The shared allocator fills any fixed-budget shortfall by repetition.
        return picks

    def _select_replay(self, segment, history, n_history, n_related, n_degraded, selector_rng):
        if self.strategy == "sddr":
            return self._select_sddr_replay(n_history, rng=selector_rng), [], 0
        return super()._select_replay(segment, history, n_history, n_related, n_degraded, selector_rng)

    def _insert_replay(self, presentation, positions, picks):
        super()._insert_replay(presentation, positions, picks)
        # Mark presentations without mutating fit, monitor or stored examples.
        compatible = set(self._compatible_ids_by_segment())
        sources = ["current"] * len(presentation)
        for index, pick in zip(positions, picks):
            ok = pick.source_segment_id in compatible
            sources[index] = "compatible_replay" if ok else "incompatible_replay"

        self._opsd_eligible = [
            self.lambda_opsd > 0 and (
                self.gate_scope == "all" or source == "compatible_replay" or
                (self.gate_scope == "current_compat_replay" and source == "current")
            ) for source in sources
        ]
        self._last_replay_log.update(
            presentation_sources=sources, opsd_eligible=self._opsd_eligible,
            gate_scope=self.gate_scope, n_scope_eligible=sum(self._opsd_eligible),
        )
        if self.strategy == "sddr":
            ids = [m.segment_id for m in self._memories if m.examples]
            probs = sddr_probabilities(ids, self._forgetting_by_segment, compatible,
                                       tau=self.tau, epsilon=self.epsilon)
            self._last_replay_log.update(
                selector_note="training-holdout degradation softmax plus compatible uniform",
                allocator_n_related=0, allocator_n_degraded=0,
                sddr_tau=self.tau, sddr_epsilon=self.epsilon,
                sddr_initial_probabilities=dict(zip(ids, probs)),
                sddr_degradation=dict(self._forgetting_by_segment),
                sddr_shape=self._current_memory.task_score_type,
                sddr_mean_words=self._current_memory.mean_gold_len,
            )
