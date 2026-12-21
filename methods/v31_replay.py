"""Follow-up replay controls with an isolated execution path for v3.1."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import random

from baselines.basic_baselines.ce_opsd_replay.method import CeOpsdReplayMethod, _format_compatible
from core.replay_budget import allocate_v31, half_up
from methods.pgdr import MONITOR_TRAIN_HOLDOUT


def identity_hash(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


class V31Replay(CeOpsdReplayMethod):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.protocol = cfg["v31"]
        self.policy = self.protocol["policy"]
        self.fixed = self.policy.startswith("fixed_")
        if self.monitor != MONITOR_TRAIN_HOLDOUT or self.budget_policy != "unified":
            raise ValueError("v3.1 requires the unified allocator and training-only monitoring")

    def stage_rng(self, stage, purpose):
        key = (self.protocol["stream"], self.protocol["seed"], stage, purpose)
        return random.Random(identity_hash(key))

    def _build_memory(self, segment, model, lora, source_examples=None):
        rng = self.stage_rng(segment.sampling_id, "memory") if self.fixed else random
        return super()._build_memory(segment, model, lora, source_examples, rng=rng)

    def _mix_current_and_replay(self, segment, current=None):
        sid = segment.segment_id
        current = list(current)
        # An example identity is its source task and position. Identical text
        # in different tasks is still distinct benchmark memory.
        history = [example for memory in self._memories for example in memory.examples]
        if self._memories and not history:
            raise ValueError(f"No lawful memory available at stage {sid}")
        n_current, n_history, n_related, n_degraded = allocate_v31(
            fit_count=len(current), history_count=len(history), policy=self.policy,
            rho=self.protocol["target_rho"],
        )
        selector_rng = self.stage_rng(sid, "selector") if self.fixed else random
        picks, ranked, fallback = self._select_replay(
            segment, history, n_history, n_related, n_degraded, selector_rng,
        )

        distinct_picks = len(picks)
        if self.fixed and picks and len(picks) < n_history:
            picks += self.stage_rng(sid, "shortfall").choices(picks, k=n_history - len(picks))
        expected_history = min(n_history, len(history)) if self.policy in {"perturb", "matched_random"} else n_history
        if len(picks) != expected_history:
            raise RuntimeError(f"Replay presentation mismatch at stage {sid}: {len(picks)} != {expected_history}")

        replacement_target = half_up(len(picks) * self.protocol["perturbation"])
        replaced = 0
        if replacement_target:
            chosen = {id(pick.example) for pick in picks}
            candidates = [ex for ex in history if id(ex) not in chosen]
            replaced = min(replacement_target, len(candidates))
            if replaced:
                rng = self.stage_rng(sid, "perturbation")
                places = rng.sample(range(len(picks)), replaced)
                for index, replacement in zip(places, self._tag_picks(rng.sample(candidates, replaced), "replacement")):
                    picks[index] = replacement

        def sample_id(example):
            return identity_hash([example.instruction, example.input, example.outputs])

        order = list(current)
        if self.fixed or n_current > len(current):
            self.stage_rng(segment.sampling_id, "current").shuffle(order)
        presentation = [order[index % len(order)] for index in range(n_current)]
        self._n_replay_used = len(picks)
        self._n_related_used = self._n_neighbor_used = sum(p.pool == "related" for p in picks)
        self._n_degraded_used = self._n_forgotten_used = sum(p.pool == "degraded" for p in picks)
        self._n_uniform_used = sum(p.pool == "random" for p in picks)
        self._fallback_count = fallback
        self._last_replay_log = self._coverage_stats(segment, picks, n_current=n_current)
        self._attach_budget_fields(
            n_current=n_current, n_replay_target=n_history, picks=picks, ranked_segment_ids=ranked,
            selector=self.policy, fallback_count=fallback, allocator_related=n_related,
            allocator_degraded=n_degraded,
        )
        # Keep stable ID hashes in addition to the private per-example replay log.
        current_ids = [sample_id(ex) for ex in presentation]
        memory_ids = [sample_id(ex) for ex in self._current_memory.examples]
        self._last_replay_log.update(
            current_ids=current_ids, memory_ids=memory_ids,
            current_plan_sha256=identity_hash(current_ids),
            current_permutation_sha256=identity_hash([sample_id(ex) for ex in order]),
            memory_plan_sha256=identity_hash(memory_ids),
            replay_repeated=max(0, len(picks) - distinct_picks),
            replay_unique_shortage=max(0, n_history - distinct_picks),
            replacement_target=replacement_target, replacement_actual=replaced,
            replacement_fraction=replaced / len(picks) if picks else 0.0,
            presentations=n_current + len(picks),
        )
        if self.protocol.get("version") in {"v3.2", "v4"}:
            related_ids = [p.source_segment_id for p in picks if p.pool == "related"]
            histogram = Counter(p.source_segment_id for p in picks)
            self._last_replay_log.update(
                candidate_task_ids=[mem.segment_id for mem in self._memories],
                compatible_task_ids=[mem.segment_id for mem in self._memories
                                     if _format_compatible(self._current_memory, mem)],
                related_source_segment_ids=related_ids,
                degraded_source_segment_ids=[p.source_segment_id for p in picks if p.pool == "degraded"],
                replay_example_sha256=[sample_id(p.example) for p in picks],
                replay_task_counts=dict(histogram), distinct_replayed_tasks=len(histogram),
                replay_top_task_share=max(histogram.values(), default=0) / max(1, len(picks)),
            )
        if self.fixed:
            # Keep the relative order of current presentations fixed across selectors.
            positions = sorted(self.stage_rng(sid, "interleave").sample(range(n_current + n_history), n_history))
            if self.protocol.get("version") in {"v3.2", "v4"}:
                self._last_replay_log["replay_insertion_positions"] = positions
            self._insert_replay(presentation, positions, picks)
        else:
            presentation += [p.example for p in picks]
            if history:
                random.shuffle(presentation)
        return presentation

    def _insert_replay(self, presentation, positions, picks):
        for index, pick in zip(positions, picks):
            presentation.insert(index, pick.example)

    def _select_replay(self, segment, history, n_history, n_related, n_degraded, selector_rng):
        if self.policy in {"fixed_random", "matched_random"}:
            replay = selector_rng.sample(history, min(n_history, len(history)))
            picks = self._tag_picks(replay, "random")
            ranked, fallback = [], 0
        elif self.policy == "inscl":
            replay = self.select_inscl(segment, n_history)
            picks = self._tag_picks(replay, "inscl")
            ranked, fallback = [], 0
        else:
            if self.policy == "fixed_compat_uniform":
                related, fallback = self._select_compat_uniform_related(n_related, rng=selector_rng)
                ranked = []
            elif self.policy in {"fixed_pgdr", "fixed_none", "matched_current", "related_only",
                                    "degraded_only", "perturb", "sdft"}:
                related, fallback, ranked = self._select_true_prototype_related(n_related, rng=selector_rng)
            else:
                raise ValueError(f"Unsupported replay policy: {self.policy}")
            degraded = self._select_degraded_excluding(n_degraded, {id(ex) for ex in related}, rng=selector_rng)
            picks = self._tag_picks(related, "related") + self._tag_picks(degraded, "degraded")
        return picks, ranked, fallback
