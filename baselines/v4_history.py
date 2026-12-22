"""Single-adapter Fixed56 adaptations of FOREVER and SERS for CITB.

FOREVER uses the update clock and replay regularizer in WoodScene/FOREVER
(src/finetune_cl_our_llama.py). The day is rescaled from 24 updates to 4
for 22 current-only updates. Each trigger consumes one budgeted pair and the
final replay consumes the remainder, instead of replaying two extra epochs.

SERS follows JerryWangJun/LLM_CL_SERS (custom/mask_gen, src/selearning.py,
src/llmtuner/tuner/sft). The released shell script references missing entry
points. We use Llama 3.1 with and without its adapter, local CPU SimCSE,
small capped candidate pools, and ten pseudo examples per task. Base greedy
answers initialize pseudo labels for ROUGE-L comparison. Report generation
as extra compute. Neither method loads test data for training.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
import math
import os
from pathlib import Path
import random
import re

import torch

from baselines.basic_baselines.ce_opsd.method import CeOpsdMethod, _batch_examples
from core.data import Example
from core.formatting import format_for_infer, format_for_train
from core.metrics_utils import rouge_l_fscore
from core.replay_budget import allocate_v31
from methods.pgdr import split_train_holdout
from methods.v31_replay import identity_hash


def _ids(rows):
    return [identity_hash([x.instruction, x.input, x.outputs]) for x in rows]


class _History(CeOpsdMethod):
    """Share CE labels, sampling seeds, optimizer and stage quotas with v4."""

    def __init__(self, cfg):
        super().__init__({**cfg, "ce_opsd": {"lambda_opsd": 0.0}})
        self.protocol = cfg["v31"]
        self.history = []
        self.sampling_id = None
        self.k = int(cfg["replay"].get("buffer_k", 10))
        if self.k != 10 or self.protocol["target_rho"] != 0.2 or self.gate_scope != "all":
            raise ValueError("Expected Fixed56, K=10 and ungated CE for history baselines")

    def rng(self, purpose):
        # Within-task draws follow a task through a permutation. Replay draws
        # depend on the chronological state of the bank.
        task_local = purpose in {"current", "memory", "infill", "wasserstein"}
        sid = self.sampling_id if task_local and self.sampling_id is not None else self.sid
        key = (self.protocol["stream"], self.protocol["seed"], sid, purpose)
        return random.Random(identity_hash(key))

    def train_on_segment(self, *, segment, model, lora, lr, epochs, batch_size):
        self.sid = segment.segment_id
        self.sampling_id = segment.sampling_id
        fit, hold, indices = split_train_holdout(segment.train, segment_id=self.sampling_id,
                                                seed=456, holdout_n=5)
        if (len(fit), len(hold), epochs, batch_size) != (45, 5, 1, 2):
            raise ValueError("Expected the 45/5 split, one epoch and batch size 2")
        if self.sid and not self.history:
            raise ValueError("Missing historical memory")
        n_current, n_hist, _, _ = allocate_v31(
            fit_count=len(fit), history_count=len(self.history), policy="fixed_random", rho=0.2,
        )
        if n_current != len(fit):
            raise ValueError("Unexpected current-example allocation")
        replay = self.rng("selector").sample(self.history, min(len(self.history), n_hist))
        repeats = n_hist - len(replay)
        if repeats:
            replay += self.rng("shortfall").choices(replay, k=repeats)
        current = list(fit)
        current_rng = self.rng("current")
        current_rng.shuffle(current)
        replay_rng = self.rng("replay_gold")
        current = [replace(ex, output=current_rng.choice(ex.outputs)) for ex in current]
        replay = [replace(ex, output=replay_rng.choice(ex.outputs)) for ex in replay]
        metrics, positions = self._train_fixed(current, replay, model, lora, lr)
        new = self._memory(fit, model, lora, metrics)
        if not 0 < len(new) <= self.k:
            raise RuntimeError("A history method produced an empty or over-budget memory")
        self.history.extend(new)
        total = n_current + n_hist
        if metrics["batches"] != math.ceil(total / 2) or metrics["supervised_examples"] != total:
            raise RuntimeError("Fixed56 training failed its supervision or update budget")
        metrics.update(
            method_variant=self.protocol["policy"] + "_fixed56_adaptation",
            n_current=n_current, n_replay=n_hist, n_replay_actual=n_hist, presentations=total,
            v4_adaptation=self.protocol["policy"],
            holdout_n=len(hold), holdout_indices=indices, eval_split_read_for_selection=False,
            memory_added=len(new), memory_size=len(self.history),
            replay_log=dict(segment_id=self.sid, selector=self.protocol["policy"], presentations=total,
                            n_current=n_current, n_replay=n_hist, n_replay_actual=n_hist,
                            replay_insertion_positions=positions, replay_repeated=repeats,
                            replay_example_sha256=_ids(replay), current_plan_sha256=identity_hash(_ids(current)),
                            memory_plan_sha256=identity_hash(_ids(new))),
        )
        return metrics


class _DriftClock:
    days = (1, 2, 4, 7, 15, 30, 60, 90, 120)

    def __init__(self, steps_per_day=4):
        self.period = steps_per_day
        self.steps = self.index = 0
        self.tau = self.day = self.mu0 = self.mu = 0.0

    def advance(self, update):
        self.steps += 1
        self.tau += update
        if self.steps == self.period:
            self.day = max(self.tau, 1e-8)
            self.mu = self.mu0 = self.tau / self.steps
        elif self.steps > self.period:
            self.mu = 0.95 * self.mu + 0.05 * update

    def due(self):
        if self.day and self.index < len(self.days) and self.tau >= self.days[self.index] * self.day:
            self.index += 1
            return True
        return False

    @property
    def beta(self):
        return min(3.0, max(0.5, self.mu / (self.mu0 + 1e-12)))


class ForeverFixed56(_History):
    def _memory(self, fit, model, lora, metrics):
        # Stratify by observed training output. Round-robin keeps the cap even
        # for open-ended tasks with more distinct labels than slots.
        groups = defaultdict(list)
        for ex in fit:
            groups[ex.output].append(ex)
        rng = self.rng("memory")
        pools = list(groups.values())
        rng.shuffle(pools)
        for pool in pools:
            rng.shuffle(pool)
        memory = []
        while len(memory) < self.k:
            for pool in pools:
                if pool and len(memory) < self.k:
                    memory.append(pool.pop())
        return memory

    def _maybe_extra_loss(self, **kwargs):
        if self.replay_beta is None:
            return None, {}
        loss = 0.001 * self.replay_beta * sum((p - anchor).float().square().sum()
                                      for p, anchor in self.anchors)
        return loss, {"anchor_loss": loss.detach().item()}

    def _train_fixed(self, current, replay, model, lora, lr):
        clock = _DriftClock()
        self.anchors = [(p, p.detach().clone()) for p in lora.trainable_parameters()] if replay else []
        results, positions, events = [], [], []
        consumed = 0

        def update(batch, n_replay):
            nonlocal consumed
            if n_replay:
                start = 2 * len(results) + len(batch) - n_replay
                positions.extend(range(start, start + n_replay))
                consumed += n_replay
            self.replay_beta = clock.beta if n_replay else None
            result = self.train_presentations(train_examples=batch, model=model, lora=lora,
                                              lr=lr, epochs=1, batch_size=2)
            results.append(result)
            if not n_replay:
                clock.advance(result["last_step_delta_l2"])

        for batch in _batch_examples(current, 2):
            if len(batch) == 1 and replay:
                # One mixed boundary update gives exactly 28 updates from 45+11.
                events.append(dict(current_steps=clock.steps, beta=clock.beta, final=True,
                                   samples=len(replay) - consumed))
                update(batch + [replay[consumed]], 1)
            else:
                update(batch, 0)
                while len(replay) - consumed >= 5 and clock.due():
                    events.append(dict(current_steps=clock.steps, beta=clock.beta, final=False, samples=2))
                    update(replay[consumed:consumed + 2], 2)
        for batch in _batch_examples(replay[consumed:], 2):
            update(batch, len(batch))
        self.anchors = []
        metrics = dict(batches=len(results), forever_events=events, drift=clock.tau,
                       steps_per_day=clock.period, calibrated_day=clock.day, lr=lr)
        metrics["train.n_steps"] = len(results)
        metrics["rollout_sampled_examples"] = sum(r["rollout_sampled_examples"] for r in results)
        for key in ("supervised_examples", "skipped_unsupervised", "num_total_tokens", "anchor_loss"):
            metrics[key] = sum(r.get(key, 0) for r in results)
        for key in ("train.loss", "train.ce", "grad_norm"):
            metrics[key] = sum(r[key] for r in results) / len(results)
        return metrics, positions


def _mask(text, rng):
    words = text.split()
    protected = {"Context:", "Question:", '"', "[", "]", ",", "not", "no", "never"}
    candidates = [i for i, w in enumerate(words) if w not in protected
                  and not re.fullmatch(r"-?\d+\.?\d*|[A-Z]{3,}", w)
                  and not (w.istitle() and len(w) > 3)]
    # The CITB stream includes one-word geography inputs.
    candidates = candidates or list(range(len(words)))
    bound = 0.3 if len(words) < 20 else 0.4 if len(words) < 100 else 0.6
    hidden = set(rng.sample(candidates, math.ceil(len(candidates) * rng.uniform(0.2, bound))))
    return " ".join("____" if i in hidden else word for i, word in enumerate(words)
                    if i not in hidden or i - 1 not in hidden)


def _cluster_indices(vectors, k):
    """Proportional cluster quotas, nearest-centroid selection and exact rounding."""
    import numpy as np
    from sklearn.cluster import KMeans

    n = len(vectors)
    if n <= k:
        return list(range(n))
    km = KMeans(n_clusters=max(1, round(k / 4)), random_state=0, n_init=1)
    labels = km.fit_predict(vectors)
    distances = np.linalg.norm(vectors - km.cluster_centers_[labels], axis=1)
    shares = np.bincount(labels) * k / n
    counts = np.floor(shares).astype(int)
    counts[np.argsort(-(shares - counts), kind="stable")[:k - counts.sum()]] += 1
    result = []
    for label, count in enumerate(counts):
        group = np.where(labels == label)[0]
        result.extend(group[np.argsort(distances[group], kind="stable")[:count]].tolist())
    return result


def _sliced_distance(left, right, seed):
    """Robust 32-projection quantile distance from the SERS SFT workflow."""
    dims = min(left.shape[-1], 32)
    q, _ = torch.linalg.qr(torch.randn(left.shape[-1], dims, generator=torch.Generator().manual_seed(seed)))
    grid = torch.linspace(0.05, 0.95, 20)

    def project(features):
        normalized = torch.nn.functional.normalize(features.float() @ q, dim=-1)
        return torch.quantile(normalized, grid, dim=0)

    return (project(left) - project(right)).abs().mean().item()


class SERSFixed56(_History):
    """SERS with a capped synthetic memory. Only pseudo rows survive the stage."""

    encoder = None

    def _encode(self, rows):
        if self.encoder is None:
            from transformers import AutoModel, AutoTokenizer
            path = Path(os.environ["ACL_ROOT"]) / "models" / "sup-simcse-roberta-base"
            self.encoder_tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
            with torch.random.fork_rng(devices=[]):
                self.encoder = AutoModel.from_pretrained(path, local_files_only=True).to("cpu").eval()
        chunks = []
        for batch in _batch_examples(rows, 8):
            text = [x.instruction + "\n\n" + x.input for x in batch]
            inputs = self.encoder_tokenizer(text, padding=True, truncation=True,
                                            max_length=510, return_tensors="pt")
            chunks.append(self.encoder(**inputs, return_dict=True).pooler_output)
        return torch.cat(chunks).float().cpu().numpy()

    @torch.no_grad()
    def _features(self, model, examples):
        # Penultimate hidden state as in SERS. Drop padding before averaging.
        pooled = []
        was_training = model.model.training
        model.model.eval()
        try:
            for batch in _batch_examples(examples, 2):
                texts = [format_for_train(model.tokenizer, x.instruction, x.input, x.output)["full_text"]
                         for x in batch]
                inputs = model.tokenizer(texts, truncation=True, max_length=model.cfg.max_seq_len,
                                         padding=True, add_special_tokens=False, return_tensors="pt")
                inputs = {name: tensor.to(model.device) for name, tensor in inputs.items()}
                out = model.model(**inputs, output_hidden_states=True, use_cache=False, return_dict=True)
                h = out.hidden_states[-2]
                mask = inputs["attention_mask"].unsqueeze(-1).to(h.dtype)
                pooled.append(((h * mask).sum(1) / mask.sum(1).clamp(min=1)).float().cpu())
                del out, h
        finally:
            model.model.train(was_training)
        return torch.cat(pooled)

    def _maybe_extra_loss(self, *, ce_rows, lora, **kwargs):
        if self.strength <= 0.15:
            return None, {}
        fraction = sum(id(row["ex"]) in self.replay_ids for row in ce_rows) / len(ce_rows)
        penalty = sum(p.float().square().mean() for p in lora.trainable_parameters())
        loss = 0.5 * self.strength * (1 - fraction) * penalty
        return loss, {"sers_regularizer": loss.detach().item()}

    def _train_fixed(self, current, replay, model, lora, lr):
        self.replay_ids = {id(x) for x in replay}
        self.strength = 0.0
        distance = None
        if replay:
            samples = self.rng("wasserstein").sample(current, len(replay))
            features = self._features(model, samples + replay)
            left, right = features.chunk(2)
            distance = _sliced_distance(left, right, self.rng("projection").getrandbits(32))
            self.strength = 0.15 + 0.45 * (1 - math.exp(-distance / 0.08))
        mixed = list(current)
        positions = sorted(self.rng("interleave").sample(range(len(current) + len(replay)), len(replay)))
        for index, ex in zip(positions, replay):
            mixed.insert(index, ex)
        metrics = self.train_presentations(train_examples=mixed, model=model, lora=lora,
                                           lr=lr, epochs=1, batch_size=2)
        metrics.update(ws_distance=distance, lambda_reg=self.strength)
        return metrics, positions

    def _infill(self, fit, model, rng):
        """Base-only one-shot contextual infill. Keep generations local."""
        candidates = []
        seen = {" ".join(x.input.casefold().split()) for x in fit}
        tok = model.tokenizer
        for _ in range(3):
            selected = rng.sample(fit, 2 * self.k)
            for batch in _batch_examples(selected, 2):
                prompts = []
                for source in batch:
                    demo = rng.choice([x for x in fit if x is not source])
                    example = " ".join(demo.input.split()[:96])
                    target = " ".join(source.input.split()[:128])
                    prompt = ("Fill the blanks marked ____ with plausible new text. Return the complete "
                              "reconstructed input only. Preserve all unmasked words.\n"
                              f"Input: {_mask(example, rng)}\nOutput: {example}\n"
                              f"Input: {_mask(target, rng)}\nOutput:")
                    prompts.append(tok.apply_chat_template([{"role": "user", "content": prompt}],
                                                           tokenize=False, add_generation_prompt=True))
                ids = tok(prompts, padding=True, truncation=True, max_length=model.cfg.max_seq_len - 128,
                          add_special_tokens=False, return_tensors="pt")
                ids = {name: tensor.to(model.device) for name, tensor in ids.items()}
                samples = model.model.generate(**ids, max_new_tokens=128, do_sample=True, top_p=0.6,
                                               temperature=0.9, repetition_penalty=1.2, num_beams=1,
                                               pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
                                               use_cache=True)
                if len(samples) != len(batch):
                    raise ValueError("Expected one SERS infill per masked input")
                self._infill_sampled += len(samples)
                for source, row in zip(batch, samples):
                    decoded = tok.decode(row[ids["input_ids"].shape[1]:], skip_special_tokens=True)
                    text = re.split(r"\n\n|###|\nInput:", decoded.strip(), maxsplit=1)[0].strip()
                    key = " ".join(text.casefold().split())
                    if key and key not in seen and "___" not in text:
                        candidates.append(Example(source.instruction, text, ""))
                        seen.add(key)
            if len(candidates) >= self.k:
                break
        if not candidates:
            raise RuntimeError("SERS failed to generate any distinct masked infill")
        return candidates

    def _evolve(self, model, lora, prompt):
        """Greedy equal-weight logit mixture on shared prefixes, two KV caches."""
        tok = model.tokenizer
        ids = tok(prompt, truncation=True, max_length=model.cfg.max_seq_len - 64,
                  add_special_tokens=False, return_tensors="pt")["input_ids"].to(model.device)
        base_cache = active_cache = None
        generated = []
        for _ in range(64):
            with lora.peft_model.disable_adapter():
                out = model.model(input_ids=ids, past_key_values=base_cache, use_cache=True)
                base_cache = out.past_key_values
                base = out.logits[:, -1, :].float().clone()
                del out
            out = model.model(input_ids=ids, past_key_values=active_cache, use_cache=True)
            active_cache = out.past_key_values
            # logaddexp gives the same argmax as the 50/50 upstream exp mixture.
            ids = torch.logaddexp(base, out.logits[:, -1, :].float()).argmax(dim=-1, keepdim=True)
            del out
            token = ids.item()
            if token == tok.eos_token_id:
                break
            generated.append(token)
        return tok.decode(generated, skip_special_tokens=True).strip()

    @torch.no_grad()
    def _memory(self, fit, model, lora, metrics):
        was_training = model.model.training
        model.model.eval()
        try:
            with lora.peft_model.disable_adapter():
                self._infill_sampled = 0
                candidates = self._infill(fit, model, self.rng("infill"))
                ids = _cluster_indices(self._encode(candidates), self.k)
                chosen = [candidates[i] for i in ids]
                prompts = [format_for_infer(model.tokenizer, x.instruction, x.input) for x in chosen]
                base = self._predict(model, prompts)
            adapted = self._predict(model, prompts)
            ranking = sorted(range(len(chosen)), key=lambda i: rouge_l_fscore(base[i], adapted[i]))
            hard = set(ranking[:len(chosen) // 5])
            memory = []
            for i, row in enumerate(chosen):
                label = self._evolve(model, lora, prompts[i]) if i in hard else adapted[i]
                label = label or adapted[i] or base[i]
                if label:
                    memory.append(Example(row.instruction, row.input, label))
            # Count attempts before deduplication and quality filtering. Greedy
            # label generation is an additional cost, separate from sampling.
            metrics["rollout_sampled_examples"] = self._infill_sampled
            metrics.update(sers_infill_sampled_examples=self._infill_sampled,
                           sers_greedy_label_examples=len(base) + len(adapted) + len(hard),
                           sers_candidates=len(candidates), sers_cluster_selected=len(chosen),
                           sers_evolved=len(hard), sers_empty_labels=len(chosen) - len(memory))
            return memory
        finally:
            model.model.train(was_training)

    @staticmethod
    def _predict(model, prompts):
        return [out.strip() for batch in _batch_examples(prompts, 2)
                for out in model.generate(batch, max_new_tokens=64, num_beams=1, do_sample=False)]


def build_history(cfg):
    return {"forever": ForeverFixed56, "sers": SERSFixed56}[cfg["v31"]["policy"]](cfg)
