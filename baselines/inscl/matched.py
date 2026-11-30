"""InsCL with local instruction tags and the common v3.1 replay budget."""
from __future__ import annotations

import json
import math
import os
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np

from baselines.basic_baselines.ce_opsd_replay.method import _frozen_instruction_embed
from core.replay_budget import largest_remainder
from methods.v31_replay import V31Replay, identity_hash

PHRASE_REVISION = "6f68f4dc2d28aadefa038c79023dc7dfd51f6495"


def transport(current, previous, embeddings):
    import ot

    left, right = np.array([embeddings[x] for x in current]), np.array([embeddings[x] for x in previous])
    cost = ot.dist(left, right, metric="cosine")
    if not np.isfinite(cost).all():
        raise ValueError("Nonfinite InsCL cosine ground cost")
    a = np.array(list(current.values()), dtype=np.float64) / current.total()
    b = np.array(list(previous.values()), dtype=np.float64) / previous.total()
    value, audit = ot.emd2(a, b, cost, return_matrix=False, log=True)
    if audit.get("warning") or not np.isfinite(value):
        raise RuntimeError(f"InsCL ot.emd2 did not converge: {audit.get('warning')}")
    return max(0.0, float(value))


def capacity_allocation(total, weights, caps):
    if total < 0 or total > sum(caps.values()):
        raise ValueError("InsCL allocation exceeds lawful memory capacity")
    remaining = total
    assigned = {key: 0 for key in caps}
    while remaining:
        active = [key for key in caps if assigned[key] < caps[key]]
        mass = [weights[key] for key in active]
        requested = largest_remainder(remaining, active, mass if any(mass) else None)
        granted = {key: min(requested[str(key)], caps[key] - assigned[key]) for key in active}
        remaining -= sum(granted.values())
        for key, count in granted.items():
            assigned[key] += count
    return assigned


def validate_tags(raw):
    data = json.loads(raw)
    if not isinstance(data, list) or not data:
        raise ValueError("Expected a nonempty JSON tag array")
    for row in data:
        if not isinstance(row, dict) or set(row) != {"tag", "explanation"} or not all(
            isinstance(value, str) and value.strip() for value in row.values()
        ):
            raise ValueError("Tags require nonempty tag and explanation strings")
    return data


class InsCLMatchedMemory(V31Replay):
    def __init__(self, cfg):
        super().__init__(cfg)
        from sentence_transformers import SentenceTransformer
        import nltk

        for corpus in ("tokenizers/punkt_tab/english/", "taggers/averaged_perceptron_tagger_eng/"):
            nltk.data.find(corpus)
        nltk.corpus.wordnet.ensure_loaded()
        self.phrase_model = SentenceTransformer(
            "whaleloops/phrase-bert", revision=PHRASE_REVISION, device="cpu", local_files_only=True,
        )
        self._inscl_task_instructions = {}
        self._inscl_embeddings = {}
        self._inscl_tags = {}
        self.phrase_vectors = {}
        self.cache = Path(os.environ["OPD_RUN_ROOT"]) / "caches" / "inscl"
        self.cache.mkdir(parents=True, exist_ok=True)
        self.inscl_audit = {}

    def _build_memory(self, segment, model, lora, source_examples=None):
        started = time.monotonic()
        fit = source_examples if source_examples is not None else segment.train
        counts = Counter(ex.instruction for ex in fit)
        self._inscl_task_instructions[segment.segment_id] = counts
        for instruction in counts:
            if instruction not in self._inscl_embeddings:
                self._inscl_embeddings[instruction] = _frozen_instruction_embed(model, lora, instruction)
                self._inscl_tags[instruction] = self.get_tags(model, lora, instruction)
        self.inscl_audit = {"tag_and_encoder_seconds": time.monotonic() - started}
        return super()._build_memory(segment, model, lora, source_examples)

    def get_tags(self, model, lora, instruction):
        if self.protocol.get("tagging_protocol") == "inscl_intent_json_v1":
            from baselines.inscl.intent_tags import constrained_tags

            return constrained_tags(self.cache, self.protocol["model_identity"], model, lora, instruction)
        prompt = (
            "You are a tagging system for instruction intentions. Identify the main intentions of the "
            f"following instruction using coarse-grained English tags.\n[begin]\n{instruction}\n[end]\n"
            'Respond with a JSON array of objects, each containing only "tag" and "explanation" strings.'
        )
        reminders = ("", "\nReturn the JSON array without Markdown fences.",
                     '\nStart with [ and end with ]. Use only valid JSON with double quotes.')
        failures = []
        for reminder in reminders:
            message = prompt + reminder
            identity = identity_hash([self.protocol["model_identity"], message, "greedy", 256])
            path = self.cache / f"{identity}.json"
            if path.is_file():
                return validate_tags(path.read_text())
            formatted = model.tokenizer.apply_chat_template(
                [{"role": "user", "content": message}], tokenize=False, add_generation_prompt=True,
            )
            with lora.peft_model.disable_adapter():
                output = model.generate([formatted], max_new_tokens=256, do_sample=False)[0]
            try:
                parsed = validate_tags(output)
            except ValueError as error:
                failures.append(str(error))
                continue
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps(parsed, ensure_ascii=False))
            temp.replace(path)
            return parsed
        raise RuntimeError(f"InsCL tag validation failed after 3 attempts for {instruction!r}: {failures}")

    def select_inscl(self, segment, total):
        if not total:
            return []
        started = time.monotonic()
        from nltk import pos_tag, word_tokenize
        from nltk.stem import WordNetLemmatizer
        from sklearn.cluster import DBSCAN

        tag_rows = []
        lemma = WordNetLemmatizer()
        for counts in self._inscl_task_instructions.values():
            for instruction in counts:
                tags = []
                for row in self._inscl_tags[instruction]:
                    clean = re.sub(r"[^A-Za-z]+", " ", row["tag"].lower()).strip()
                    normalized = " ".join(
                        lemma.lemmatize(word, {"J": "a", "V": "v", "N": "n", "R": "r"}.get(pos[0], "n"))
                        for word, pos in pos_tag(word_tokenize(clean))
                    )
                    if normalized:
                        tags.append(normalized)
                if not tags:
                    raise RuntimeError(f"InsCL produced no normalized tags for {instruction!r}")
                tag_rows.append((instruction, tags))
        counts = Counter(tag for _, tags in tag_rows for tag in tags)
        unique = list(counts)
        missing = [tag for tag in unique if tag not in self.phrase_vectors]
        if missing:
            self.phrase_vectors.update(zip(missing, self.phrase_model.encode(missing, show_progress_bar=False)))
        labels = DBSCAN(eps=0.1, min_samples=5, metric="cosine").fit_predict(
            np.stack([self.phrase_vectors[tag] for tag in unique])
        )
        representatives = {}
        for tag, label in zip(unique, labels):
            if label >= 0 and (label not in representatives or counts[tag] > counts[representatives[label]]):
                representatives[label] = tag
        names = {tag: representatives.get(label, tag) for tag, label in zip(unique, labels)}
        canonical = [(instruction, {names[tag] for tag in tags}) for instruction, tags in tag_rows]
        freq = Counter(tag for _, tags in canonical for tag in tags)
        scores = {instruction: sum(math.log(len(canonical) / freq[tag]) for tag in tags)
                  for instruction, tags in canonical}
        current = self._inscl_task_instructions[segment.segment_id]
        memory = {m.segment_id: m.examples for m in self._memories}
        distances = {sid: transport(current, self._inscl_task_instructions[sid], self._inscl_embeddings)
                     for sid in memory}
        quotas = capacity_allocation(total, distances, {sid: len(rows) for sid, rows in memory.items()})
        rng = self.stage_rng(segment.segment_id, "inscl_samples")
        selected, zero_info = [], []
        for sid, rows in memory.items():
            pool = list(rows)
            for _ in range(quotas[sid]):
                weights = [scores[ex.instruction] for ex in pool]
                if not any(weights) and sid not in zero_info:
                    zero_info.append(sid)
                index = rng.choices(range(len(pool)), weights=weights if any(weights) else None)[0]
                selected.append(pool.pop(index))
        self.inscl_audit.update({
            "distances": distances, "quotas": quotas, "zero_distance": not any(distances.values()),
            "zero_info_tasks": zero_info, "selection_seconds": time.monotonic() - started,
        })
        return selected

    def train_on_segment(self, **kwargs):
        metrics = super().train_on_segment(**kwargs)
        metrics.update(inscl_audit=self.inscl_audit, inscl_seen_instructions=len(self._inscl_tags))
        return metrics
