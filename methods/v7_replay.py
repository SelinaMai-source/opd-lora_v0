"""Controlled v7 replay. Edit ReplayPick objects before inserting into the CE stream."""
from collections import Counter
from types import SimpleNamespace

from baselines.basic_baselines.ce_opsd.method import encode_v7, encoding_digest, reference_index_v7
from baselines.basic_baselines.ce_opsd_replay.method import ReplayPick
from methods.jrd import donors, plan, validate_change
from methods.v31_replay import identity_hash
from methods.v4_replay import V4Replay
from methods.v7_monitor import priorities


class V7Replay(V4Replay):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.code = cfg["v7_method"]
        if (self.tau, self.epsilon, self.task_cap) != (.2, .25, 3) or (
                self.lambda_opsd != (0. if self.code == "C+" else .2) or self.gate_scope != "open_replay"):
            raise ValueError("Wrong controlled_v7 configuration")
        self._v7_monitor = {}
        self._v7_original_ids = {}
        self._encodings = {}

    def _select_sddr_replay(self, n, *, rng):
        # The distribution and overflow procedure are inherited. A source draw
        # no longer consumes the stream used for uniform within-source indices.
        example = self.stage_rng(self._stage.segment_id, "replay_example")
        return super()._select_sddr_replay(n, rng=SimpleNamespace(choices=rng.choices, randrange=example.randrange))

    def _training_examples(self, *, segment, model, lora):
        i = segment.segment_id
        if (set(self._v7_monitor) != set(range(i)) or set(self._v7_original_ids) != set(range(i))
                or {m.segment_id for m in self._memories} != set(range(i))
                or str(segment.sampling_id) in {v[0] for v in self._v7_original_ids.values()}):
            raise ValueError("Incomplete or invalid pre-stage training history")
        self._stage, self._encoding_model = segment, model
        try:
            examples = super()._training_examples(segment=segment, model=model, lora=lora)
        finally:
            self._stage = self._encoding_model = None
        self._v7_original_ids[i] = (str(segment.sampling_id), segment.segment_name)
        return examples

    def _describe(self, sid, ex, pos):
        source, name = self._v7_original_ids[sid]
        index = reference_index_v7(self.v7_context, pos, ex)
        cache_key = (sid, id(ex), index)
        if cache_key not in self._encodings:
            model = self._encoding_model
            _, _, enc, ref, eligible = encode_v7(self.v7_context, pos, ex, model,
                                                 model.tokenizer, int(model.cfg.max_seq_len))
            if ref != index:
                raise ValueError("Reference changed during planning")
            self._encodings[cache_key] = dict(stage=sid, source=source, source_name=name,
                sha256=identity_hash([ex.instruction, ex.input, ex.outputs]), reference=ref,
                encoding=encoding_digest(enc), length=len(enc.full_ids), eligible=eligible)
        return dict(self._encodings[cache_key], position=pos)

    def _insert_replay(self, presentation, positions, picks):
        seg = self._stage
        stage, seed = seg.segment_id, self.protocol["seed"]
        self.v7_context = dict(seed=seed, stage=stage, method=self.code)
        initial = [self._describe(p.source_segment_id, p.example, j)
                   for j, p in zip(positions, picks, strict=True)]
        scores = {self._v7_original_ids[i][0]: v for i, v in priorities(self._v7_monitor).items()}
        present = {r["source"] for r in initial}
        outside = {self._v7_original_ids[m.segment_id][0]: m for m in self._memories
                   if self._v7_original_ids[m.segment_id][0] not in present}
        # Cache all legal donor-position alternatives for frozen-state sensitivity.
        external = {}
        for r in donors(seed, stage, initial):
            j = r["position"]
            pool = external[str(j)] = {}
            for src, mem in outside.items():
                options = [i for i, ex in enumerate(mem.examples)
                           if self._describe(mem.segment_id, ex, j)["eligible"]]
                if options:
                    pool[src] = options
        d = plan(seed, stage, self.code, initial, scores, external)
        if d["exchanged"]:
            mem = outside[d["incoming"]]
            ex = mem.examples[d["memory_index"]]
            picks[positions.index(d["donor"])] = ReplayPick(ex, "sddr", mem.segment_id, ex.instruction, ex.input)
        final = [self._describe(p.source_segment_id, p.example, j)
                 for j, p in zip(positions, picks, strict=True)]
        log = self._last_replay_log
        log.update(self._coverage_stats(seg, picks, n_current=len(presentation)))
        counts = Counter(p.source_segment_id for p in picks)
        log.update(n_unique=log["unique_pairs"], replay_example_sha256=[r["sha256"] for r in final],
                   replay_task_counts=dict(counts), distinct_replayed_tasks=len(counts),
                   replay_top_task_share=max(counts.values(), default=0)/max(1, len(picks)))
        super()._insert_replay(presentation, positions, picks)
        validate_change(initial, final, d, log["sddr_effective_task_cap"])
        sources = [None]*len(presentation)
        eligible = [False]*len(presentation)
        for p, r in zip(picks, final, strict=True):
            j = r["position"]
            if presentation[j] is not p.example:
                raise ValueError("Incorrect replay insertion")
            sources[j], eligible[j] = r["source"], r["eligible"]
        self._opsd_eligible = eligible
        self.v7_context.update(sources=sources, selected=[i in d["selected"] for i in range(len(presentation))])
        log.update(jrd=dict(d, scores=scores, initial=initial, final=final, external=external),
                   opsd_eligible=eligible, n_scope_eligible=sum(eligible))

    def train_presentations(self, **kwargs):
        metrics = super().train_presentations(**kwargs)
        for slot in self._last_replay_log["jrd"]["final"]:
            j = slot["position"]
            for field, key in (("sha256", "sample_sha256"), ("length", "lengths"),
                               ("reference", "reference_indices"), ("encoding", "encoding_sha256"),
                               ("eligible", "eligible")):
                if metrics["v7_"+key][j] != slot[field]:
                    raise ValueError(f"Encoded replay differs from the actual plan at {j}: {field}")
        return metrics
