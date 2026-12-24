"""Fixed56 adapters. Original authors' repositories remain immutable.

The adapter layer gives external methods only presentation rows. Evaluation
answers and the five monitoring rows are never included in that interface.
"""
from dataclasses import replace
from importlib import import_module
import random

from methods.pgdr import split_train_holdout
from methods.v31_replay import identity_hash

LOCAL = {"kpig": "KPIGMethod", "clora": "CLoRAMethod"}


def current_pool(segment, protocol):
    # Sampling belongs to the original task. Quotas depend on when it arrives.
    fit, holdout, indices = split_train_holdout(
        segment.train, seed=456, segment_id=segment.sampling_id, holdout_n=5,
    )
    if (len(fit), len(holdout)) != (45, 5):
        raise ValueError("Expected 45 fit rows and five monitors")
    ordered = list(fit)
    rng = random.Random(identity_hash((protocol["stream"], protocol["seed"], segment.sampling_id, "current")))
    rng.shuffle(ordered)
    if segment.segment_id and protocol["policy"] != "kpig":
        ordered.extend(ordered[:11])
    # Legacy CE methods consume .output. Use a sampled gold, keeping .outputs intact.
    rows = [replace(ex, output=rng.choice(ex.outputs)) for ex in ordered]
    return replace(segment, train=rows, eval=[]), indices


class MatchedExternal:
    def __init__(self, cfg, method):
        self.protocol = cfg["v31"]
        self.method = method
        self.policy = self.protocol["policy"]

    def prepare_adapters(self, lora):
        if hasattr(self.method, "prepare_adapters"):
            self.method.prepare_adapters(lora)

    def on_segment_start(self, *, segment, model, lora):
        self.stage, self.indices = current_pool(segment, self.protocol)
        if hasattr(self.method, "on_segment_start"):
            return self.method.on_segment_start(segment=self.stage, model=model, lora=lora)
        return {}

    def train_on_segment(self, *, segment, **kwargs):
        stage = self.stage
        if segment.segment_id != stage.segment_id:
            raise RuntimeError("Mismatched task")
        n_history = 0
        if self.policy in {"sdft", "sft", "opsd"}:
            metrics = self.method.train_presentations(train_examples=stage.train, **kwargs)
        elif self.policy == "kpig":
            metrics, n_history = self._kpig(stage, **kwargs)
        else:
            metrics = self.method.train_on_segment(segment=stage, **kwargs)
        # These methods use supervised or masked forward passes only.
        if self.policy in {"kpig", "clora", "slora"}:
            metrics["rollout_sampled_examples"] = 0
        total = len(stage.train) + n_history
        if total != (56 if stage.segment_id else 45):
            raise ValueError("Fixed56 budget mismatch")
        metrics.update(presentations=total, n_current=len(stage.train), n_replay_actual=n_history,
                       holdout_indices=self.indices, v4_adaptation=self.policy)
        return metrics

    def _kpig(self, stage, **kwargs):
        # v3 KPIG selects ten low-IG examples per task and otherwise reuses the
        # entire buffer. Bound training to 11 historical presentations here.
        method = self.method
        bank, labels = method._memory_pairs, method._memory_targets
        active = []
        if stage.segment_id:
            rng = random.Random(identity_hash((self.protocol["stream"], self.protocol["seed"],
                                               stage.segment_id, "selector")))
            active = rng.sample(range(len(bank)), min(len(bank), 11))
            active += rng.choices(active, k=11-len(active))
        method._memory_pairs = [bank[i] for i in active]
        method._memory_targets = [labels[i] for i in active]
        try:
            metrics = method.train_on_segment(segment=stage, **kwargs)
            bank.extend(method._memory_pairs[len(active):])
            labels.extend(method._memory_targets[len(active):])
        finally:
            method._memory_pairs, method._memory_targets = bank, labels
        metrics["kpig_memory"] = len(bank)
        return metrics, len(active)


def build_external(cfg):
    policy = cfg["v31"]["policy"]
    if policy in {"sft", "opsd"}:
        from baselines.basic_baselines.ce_opsd.method import CeOpsdMethod
        return MatchedExternal(cfg, CeOpsdMethod(cfg))
    if policy == "sdft":
        from baselines.sdft.ema import SDFTEMAMethod
        return MatchedExternal(cfg, SDFTEMAMethod(cfg))
    if policy in {"forever", "sers"}:
        from baselines.v4_history import build_history
        return build_history(cfg)
    if policy in {"slora", "parsp"}:
        from baselines.v4_subspace import build_subspace
        return MatchedExternal(cfg, build_subspace(cfg))
    if policy not in LOCAL:
        raise ValueError(f"Unknown external adaptation {policy}")
    cls = getattr(import_module(f"baselines.{policy}.method"), LOCAL[policy])
    return MatchedExternal(cfg, cls(cfg))
