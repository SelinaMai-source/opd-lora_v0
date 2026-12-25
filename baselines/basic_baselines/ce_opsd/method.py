from __future__ import annotations

import hashlib
import math
import random
from typing import Any, Dict, List, Optional, Sequence

from baselines.basic_baselines.opsd.method import (
    causal_lm_ce,
    pad_right,
    pad_right_labels,
    run_opsd_step,
)
from methods.opsd import apply_example_gates, ce_plus_opsd, rollout_gate
from core.data import Example, Segment
from core.formatting import format_for_infer
from core.metrics_utils import rouge_l_fscore, token_f1
from core.train_labels import build_supervised_labels

# CNN/DM-scale sequences already fill ~47GiB after one forward; skip the extra
# OPSD student/teacher forwards (same cutoff as neg_opsd). Keep CE only.
_LONG_SEQ_SKIP_OPSD = 1024


def _stream_seed(context, stream, index):
    # The address is stable on resume and identical across methods.
    key = f"controlled_v6|{context['seed']}|{context['stage']}|{stream}|{index}"
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")


def _controlled_call(context, stream, index, device, fn, *args, **kwargs):
    """Scope randomness to one forward. Checkpointed backward reuses its forward RNG."""
    if context is None:
        return fn(*args, **kwargs)
    import numpy as np
    import torch

    seed = _stream_seed(context, stream, index)
    device = torch.device(device)
    devices = [device] if device.type == "cuda" else []
    python_state, numpy_state = random.getstate(), np.random.get_state()
    with torch.random.fork_rng(devices=devices):
        try:
            random.seed(seed)
            np.random.seed(seed % (2**32))
            torch.random.default_generator.manual_seed(seed)
            if devices:
                with torch.cuda.device(device):
                    torch.cuda.manual_seed(seed)
            return fn(*args, **kwargs)
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)


def _prepare_v6(context, train_examples, eligibility, model, tokenizer, max_len, metrics):
    """Encode once before any draws so representatives compete across the entire stage."""
    from methods.rrd import choose_rollouts

    encoded, indices, lengths = [], [], []
    for i, ex in enumerate(train_examples):
        golds = _example_golds(ex)
        idx = random.Random(_stream_seed(context, "reference", i)).randrange(len(golds))
        enc = _encode_supervised(model, tokenizer, ex.instruction, ex.input, golds[idx], max_len)
        if not _has_supervised(enc.labels):
            raise ValueError(f"controlled_v6 requires a supervised CE target at position {i}")
        indices.append(idx)
        lengths.append(len(enc.full_ids))
        encoded.append((golds, golds[idx], enc))
    eligible = [ok and n < _LONG_SEQ_SKIP_OPSD for ok, n in zip(eligibility, lengths, strict=True)]
    selected, decisions = choose_rollouts(context, eligible)
    if len(selected) != len(encoded) or any(type(v) is not bool or (v and not eligible[i])
                                            for i, v in enumerate(selected)):
        raise ValueError("Invalid controlled_v6 rollout mask")
    metrics.update(v6_lengths=lengths, v6_reference_indices=indices, v6_eligible=eligible,
                   v6_decisions=decisions, v6_selected=selected, v6_effective=[False] * len(encoded),
                   v6_rollout_tokens=[0] * len(encoded), teacher_calls=0,
                   opsd_skipped_selection=sum(eligible) - sum(selected))
    return encoded


def reference_index_v7(context, index, ex):
    """Reproduce v6 reference draws at the destination position, including swaps."""
    return random.Random(_stream_seed(context, "reference", index)).randrange(len(_example_golds(ex)))


def encoding_digest(enc):
    """Hash the CE ids, unpadded attention mask and labels at a position."""
    from methods.v31_replay import identity_hash
    return identity_hash([enc.full_ids, [1] * len(enc.full_ids), enc.labels])


def _invalid_v7(ce_gold, enc):
    if not ce_gold.strip():
        return "empty_reference"
    if not _has_supervised(enc.labels[1:]):
        return "no_ce_target"
    if len(enc.full_ids) >= _LONG_SEQ_SKIP_OPSD:
        return "length_limit"
    return ""


def encode_v7(context, index, ex, model, tokenizer, max_len):
    """Shared by prospective replay planning and actual post-swap CE training."""
    golds = _example_golds(ex)
    idx = reference_index_v7(context, index, ex)
    enc = _encode_supervised(model, tokenizer, ex.instruction, ex.input, golds[idx], max_len)
    return golds, golds[idx], enc, idx, not _invalid_v7(golds[idx], enc)


def _prepare_v7(context, train_examples, eligibility, model, tokenizer, max_len, metrics):
    from methods.v31_replay import identity_hash

    # Recompute after replacement. Never reuse stale labels, ids or attention masks.
    selected = list(context["selected"])
    encoded, indices, reasons, identities = [], [], [], []
    for i, (ex, src, expected, chosen) in enumerate(zip(
            train_examples, context["sources"], eligibility, selected, strict=True)):
        golds, target, enc, idx, allowed = encode_v7(context, i, ex, model, tokenizer, max_len)
        if expected != (src is not None and allowed) or type(chosen) is not bool or (chosen and not expected):
            raise ValueError(f"Stale controlled_v7 eligibility or selection at position {i}")
        indices.append(idx)
        encoded.append((golds, target, enc))
        reasons.append(_invalid_v7(target, enc))
        identities.append(identity_hash([ex.instruction, ex.input, ex.outputs]))
    if sum(selected) > 2 or (context["method"] == "C+" and any(selected)):
        raise ValueError("Invalid controlled_v7 distillation budget")
    metrics.update(v7_lengths=[len(enc.full_ids) for _, _, enc in encoded],
                   v7_reference_indices=indices, v7_invalid_reasons=reasons,
                   v7_sample_sha256=identities, v7_encoding_sha256=[encoding_digest(x[2]) for x in encoded],
                   v7_eligible=list(eligibility), v7_selected=selected, v7_effective=[False]*len(encoded),
                   v7_rollout_tokens=[0]*len(encoded), v7_prefixes=[], teacher_calls=0,
                   opsd_skipped_selection=sum(eligibility)-sum(selected))
    return encoded


class CeOpsdMethod:
    """
    Same-step CE + on-policy OPSD: L = L_CE + λ L_OPSD.

    - CE: randomly pick one gold from ``ex.outputs`` (the only gold if singleton).
    - OPSD: student rollout on current instruction+input only; teacher gold is the
      reference with highest Token F1 vs the rollout (ROUGE-L tie-break).
    - Not v1 ``gold_opsd`` (off-policy KL on gold tokens).
    """

    name = "ce_opsd"

    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg
        opsd_cfg = cfg.get("opsd", {}) if isinstance(cfg.get("opsd", {}), dict) else {}
        ce_cfg = cfg.get("ce_opsd", {}) if isinstance(cfg.get("ce_opsd", {}), dict) else {}
        self.lambda_opsd = float(ce_cfg.get("lambda_opsd", 0.2))
        self.divergence = str(opsd_cfg.get("divergence", "jsd")).strip().lower()
        if self.divergence not in {"jsd", "kl"}:
            raise ValueError(f"opsd.divergence must be 'jsd' or 'kl', got: {self.divergence}")
        self.beta = float(opsd_cfg.get("beta", 0.5))
        self.rollout_temperature = float(opsd_cfg.get("rollout_temperature", 1.0))
        self.rollout_top_p = float(opsd_cfg.get("rollout_top_p", 1.0))
        self.rollout_max_new_tokens = int(opsd_cfg.get("rollout_max_new_tokens", 0))
        self.teacher_format_constraint = bool(opsd_cfg.get("teacher_format_constraint", True))
        self.student_tokens = str(opsd_cfg.get("student_tokens", "on_policy")).strip().lower()
        if self.student_tokens not in {"on_policy", "gold"}:
            raise ValueError(
                f"opsd.student_tokens must be 'on_policy' or 'gold', got: {self.student_tokens}"
            )

        self.gate_scope = opsd_cfg.get("gate_scope", "all")
        self.max_length_ratio = float(opsd_cfg.get("max_length_ratio", 4.0))
        self.log_diagnostics = opsd_cfg.get("log_diagnostics", False)
        if not isinstance(self.log_diagnostics, bool):
            raise ValueError("Expected boolean opsd.log_diagnostics")
        self.require_positive_f1 = opsd_cfg.get("require_positive_f1", True)
        self.short_answer_max_words = opsd_cfg.get("short_answer_max_words", 0)
        if not isinstance(self.require_positive_f1, bool):
            raise ValueError("Expected boolean opsd.require_positive_f1")
        if type(self.short_answer_max_words) is not int or self.short_answer_max_words < 0:
            raise ValueError("Expected non-negative integer opsd.short_answer_max_words")
        self._opsd_eligible: Optional[List[bool]] = None
        scopes = {"all", "compat_replay", "current_compat_replay"}
        if self.cfg.get("controlled_v7"):
            scopes.add("open_replay")
        if self.gate_scope not in scopes:
            raise ValueError("Unknown opsd.gate_scope")
        if self.gate_scope != "all" and self.student_tokens != "on_policy":
            raise ValueError("Gated OPSD requires on-policy rollouts")
        if self.rollout_temperature < 0 or not math.isfinite(self.rollout_temperature):
            raise ValueError("Expected finite non-negative opsd.rollout_temperature")
        if not math.isfinite(self.max_length_ratio) or self.max_length_ratio < 1:
            raise ValueError("Expected opsd.max_length_ratio >= 1")

    def on_segment_start(self, *, segment: Segment, model: Any, lora: Any) -> Dict[str, Any]:
        if "default" in lora.list_adapters():
            lora.set_active_adapter("default")
        return {"active_adapter": lora.get_active_adapter_name()}

    def _training_examples(self, *, segment: Segment, model: Any, lora: Any) -> List[Example]:
        return list(segment.train)

    def _teacher_prototypes_for(self, ex: Example) -> Optional[List[Dict[str, Any]]]:
        return None

    def _maybe_extra_loss(self, **_kwargs: Any):
        return None, {}

    def train_on_segment(
        self,
        *,
        segment: Segment,
        model: Any,
        lora: Any,
        lr: float,
        epochs: int,
        batch_size: int,
    ) -> Dict[str, Any]:
        train_examples = self._training_examples(segment=segment, model=model, lora=lora)
        return self.train_presentations(
            train_examples=train_examples, model=model, lora=lora, lr=lr, epochs=epochs, batch_size=batch_size,
        )

    def train_presentations(self, *, train_examples, model, lora, lr, epochs, batch_size):
        import torch

        tokenizer = model.tokenizer
        device = model.device
        max_len = int(model.cfg.max_seq_len)
        pad_id = int(tokenizer.pad_token_id)
        max_new = self.rollout_max_new_tokens or int(model.cfg.gen_max_new_tokens)

        metrics: Dict[str, Any] = {"batches": 0}
        ce_vals: List[float] = []
        opsd_vals: List[float] = []
        loss_vals: List[float] = []
        grad_norms: List[float] = []
        lr_values: List[float] = []
        rollout_token_total = 0
        rollout_count = 0
        skipped_long = 0
        skipped_scope = skipped_quality = 0
        sampled_count = sampled_tokens = 0
        eligibility = self._opsd_eligible
        if self.gate_scope != "all" and eligibility is None:
            raise ValueError("Missing per-presentation OPSD eligibility mask")
        if eligibility is not None and len(eligibility) != len(train_examples):
            raise ValueError("Stale OPSD eligibility mask")

        protocol = self.cfg.get("v31", {})
        use_picked_gold = protocol.get("version") == "v4" and protocol.get("policy") in {
            "sft", "opsd", "forever", "sers",
        }
        diagnostics = None
        if self.log_diagnostics:
            from methods.v4_diagnostics import Diagnostics

            sources = getattr(self, "_last_replay_log", {}).get("presentation_sources", [])
            if (self.divergence != "jsd" or self.lambda_opsd <= 0 or epochs != 1 or
                    self.student_tokens != "on_policy" or len(sources) != len(train_examples)):
                raise ValueError("Diagnostics require one pass of labelled on-policy JSD presentations")
            diagnostics = Diagnostics(sources)

        v7 = self.cfg.get("controlled_v7", False)
        context = getattr(self, "v7_context" if v7 else "v6_context", None)
        if v7:
            from methods import v7_prefix

            if (not context or epochs != 1 or eligibility is None or self.student_tokens != "on_policy"
                    or self.lambda_opsd != (0. if context["method"] == "C+" else .2)
                    or self.divergence != "jsd" or self.beta != .5 or not 0 < max_new <= 64):
                raise ValueError("Invalid controlled_v7 training context")
            encoded = _prepare_v7(context, train_examples, eligibility, model, tokenizer, max_len, metrics)
        elif context is not None:
            if (epochs != 1 or eligibility is None or self.student_tokens != "on_policy"
                    or (context["method"] == "C") != (self.lambda_opsd == 0)):
                raise ValueError("Expected one controlled_v6 replay pass with the registered CE/OPSD mode")
            encoded = _prepare_v6(context, train_examples, eligibility, model, tokenizer, max_len, metrics)

        batch_idx = 0
        supervised_examples = 0
        supervised_tokens = 0
        for _ in range(max(1, epochs)):
            for j, batch in enumerate(_batch_examples(train_examples, batch_size)):
                ce_rows: List[Dict[str, Any]] = []
                for i, ex in enumerate(batch, start=j * max(1, int(batch_size))):
                    if context is not None:
                        golds, ce_gold, enc = encoded[i]
                    else:
                        golds = _example_golds(ex)
                        # External adapters already drew this CE label with their local RNG.
                        # Preserve all references for the OPSD teacher.
                        ce_gold = ex.output if use_picked_gold else random.choice(golds)
                        enc = _encode_supervised(model, tokenizer, ex.instruction, ex.input, ce_gold, max_len)
                    if not _has_supervised(enc.labels):
                        continue
                    if "v31" in self.cfg:
                        supervised_examples += 1
                        supervised_tokens += sum(label != -100 for label in enc.labels[1:])
                    ce_rows.append(
                        {
                            "ex": ex,
                            "golds": golds,
                            "ce_gold": ce_gold,
                            "enc": enc,
                            "long": len(enc.full_ids) >= _LONG_SEQ_SKIP_OPSD,
                            "opsd_eligible": eligibility is None or eligibility[i],
                            "presentation_index": i,
                        }
                    )
                if not ce_rows:
                    continue

                apply_opsd = float(self.lambda_opsd) > 0.0
                opsd_rows = [row for row in ce_rows if not row["long"]] if apply_opsd else []
                skipped_long += (len(ce_rows) - len(opsd_rows)) if apply_opsd else 0
                if eligibility is not None:
                    in_scope = apply_example_gates(opsd_rows, [r["opsd_eligible"] for r in opsd_rows])
                    skipped_scope += len(opsd_rows) - len(in_scope)
                    opsd_rows = in_scope
                if context is not None:
                    selected = metrics["v7_selected" if v7 else "v6_selected"]
                    opsd_rows = [r for r in opsd_rows if selected[r["presentation_index"]]]
                if apply_opsd and any(row["long"] for row in ce_rows):
                    torch.cuda.empty_cache()

                # λ<=0 is true CE: do not rollout / run_opsd_step / backprop 0*opsd.
                # student_tokens=gold: fixed-reference (off-policy) span; default on_policy.
                rollouts: List[List[int]] = []
                if apply_opsd and opsd_rows:
                    if self.student_tokens == "gold":
                        for row in opsd_rows:
                            gold = str(row["ce_gold"])
                            row["teacher_gold"] = gold
                            rollouts.append(_gold_rollout_ids(tokenizer, gold))
                    else:
                        student_prompts = [
                            format_for_infer(tokenizer, row["ex"].instruction, row["ex"].input)
                            for row in opsd_rows
                        ]
                        rollouts = _controlled_call(
                            context, "rollout", j, device, model.sample_rollouts,
                            student_prompts,
                            max_new_tokens=max_new,
                            temperature=self.rollout_temperature,
                            top_p=self.rollout_top_p,
                        )
                        if len(rollouts) != len(opsd_rows):
                            raise ValueError("Expected one rollout per eligible presentation")
                        sampled_count += len(rollouts)
                        sampled_tokens += sum(map(len, rollouts))
                        if v7:
                            opsd_rows, rollouts = v7_prefix.select_prefixes(
                                opsd_rows, rollouts, tokenizer, max_new, _nearest_gold_with_f1, metrics)
                        else:
                            gates = []
                            for row, ro in zip(opsd_rows, rollouts):
                                if context is not None:
                                    metrics["v6_rollout_tokens"][row["presentation_index"]] = len(ro)
                                pred = tokenizer.decode(ro, skip_special_tokens=True) if ro else ""
                                if self.gate_scope == "all":
                                    row["teacher_gold"] = _pick_nearest_gold(pred, row["golds"])
                                else:
                                    gold, f1 = _nearest_gold_with_f1(pred, row["golds"])
                                    row["teacher_gold"] = gold
                                    gates.append(rollout_gate(
                                        pred, gold, f1, self.max_length_ratio,
                                        require_positive_f1=self.require_positive_f1,
                                        short_answer_max_words=self.short_answer_max_words,
                                    ))
                            if gates:
                                skipped_quality += len(gates) - sum(gates)
                                opsd_rows = apply_example_gates(opsd_rows, gates)
                                rollouts = apply_example_gates(rollouts, gates)

                if hasattr(model, "model") and hasattr(model.model, "train"):
                    model.model.train()

                s_ids_list = [row["enc"].full_ids for row in ce_rows]
                s_labels_list = [row["enc"].labels for row in ce_rows]
                s_ids, s_mask = pad_right(s_ids_list, pad_id=pad_id, device=device)
                s_labels = pad_right_labels(s_labels_list, device=device)
                student_logits = _controlled_call(
                    context, "ce_dropout", j, device, model.forward_logits, s_ids, s_mask,
                )
                ce = causal_lm_ce(student_logits, s_labels)

                opsd_loss = None
                opsd_val = 0.0
                if apply_opsd and opsd_rows:
                    b_pairs = [(row["ex"].instruction, row["ex"].input) for row in opsd_rows]
                    b_targets = [str(row["teacher_gold"]) for row in opsd_rows]
                    teacher_protos = [
                        self._teacher_prototypes_for(row["ex"]) for row in opsd_rows
                    ]
                    step = _controlled_call(
                        context, "opsd", j, device, run_opsd_step,
                        model=model,
                        lora=lora,
                        b_pairs=b_pairs,
                        b_targets=b_targets,
                        lr=lr,
                        divergence=self.divergence,
                        beta=self.beta,
                        rollout_temperature=self.rollout_temperature,
                        rollout_top_p=self.rollout_top_p,
                        rollout_max_new_tokens=self.rollout_max_new_tokens,
                        teacher_source="base",
                        teacher_format_constraint=self.teacher_format_constraint,
                        rollouts=rollouts,
                        do_step=False,
                        teacher_prototypes=teacher_protos,
                        diagnostics=diagnostics is not None,
                        **({"v7_trace": True} if v7 else {}),
                    )
                    if not step.get("skipped"):
                        if v7:
                            v7_prefix.record_forward(metrics, opsd_rows, rollouts, step)
                        elif context is not None:
                            # run_opsd_step makes one batched teacher forward over nonempty continuations.
                            metrics["teacher_calls"] += 1
                            for row, ro in zip(opsd_rows, rollouts, strict=True):
                                metrics["v6_effective"][row["presentation_index"]] = bool(ro)
                        if diagnostics is not None:
                            diagnostics.observe(batch_idx, step.pop("diagnostic_rows"), opsd_rows)
                        opsd_loss = step["loss_tensor"]
                        opsd_val = float(step["loss"])
                        rollout_token_total += int(step["rollout_token_total"])
                        rollout_count += int(step["rollout_count"])

                loss = ce_plus_opsd(ce, opsd_loss, self.lambda_opsd)
                if bool(torch.isnan(loss).item()) or bool(torch.isinf(loss).item()):
                    raise RuntimeError(f"ce_opsd loss is NaN/Inf: {float(loss.item())}")

                # Backward CE+OPSD first and free that graph before metric/neg
                # extra forwards. Stacking ranking/closed-pref graphs on a live
                # CE+OPSD graph OOMs Llama-8B (~47GiB) even when seq < 1024.
                model._last_lr = float(lr)
                if diagnostics is not None and opsd_loss is not None:
                    diagnostics.backward(batch_idx, ce, self.lambda_opsd * opsd_loss, lora)
                else:
                    loss.backward()
                ce_item = float(ce.detach().item())
                loss_item = float(loss.detach().item())
                del student_logits, s_ids, s_mask, s_labels, ce, opsd_loss, loss
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                extra_loss, extra_stats = self._maybe_extra_loss(
                    batch_idx=batch_idx,
                    ce_rows=ce_rows,
                    model=model,
                    lora=lora,
                    tokenizer=tokenizer,
                    device=device,
                    max_len=max_len,
                    pad_id=pad_id,
                    max_new=max_new,
                )
                if extra_loss is not None:
                    if bool(torch.isnan(extra_loss).item()) or bool(torch.isinf(extra_loss).item()):
                        raise RuntimeError(f"ce_opsd extra loss is NaN/Inf: {float(extra_loss.item())}")
                    extra_loss.backward()
                    loss_item += float(extra_loss.detach().item())
                    for k, v in extra_stats.items():
                        metrics[k] = metrics.get(k, 0.0) + float(v)
                del extra_loss

                step_stats = lora.step_adapter()
                if self.cfg.get("v31", {}).get("policy") == "forever":
                    # FOREVER calibrates replay on optimizer updates, not loss/gradients.
                    metrics["last_step_delta_l2"] = float(step_stats["lora_param_delta_l2"])

                ce_vals.append(ce_item)
                opsd_vals.append(opsd_val)
                loss_vals.append(loss_item)
                grad_norms.append(float(step_stats.get("grad_norm", 0.0)))
                lr_values.append(float(step_stats.get("lr", lr)))
                metrics["batches"] += 1
                batch_idx += 1

        metrics["train.loss"] = sum(loss_vals) / max(1, len(loss_vals))
        metrics["train.ce"] = sum(ce_vals) / max(1, len(ce_vals))
        metrics["train.opsd"] = sum(opsd_vals) / max(1, len(opsd_vals))
        metrics["lambda_opsd"] = float(self.lambda_opsd)
        metrics["opsd_applied"] = bool(float(self.lambda_opsd) > 0.0)
        metrics["opsd_skipped_lambda"] = bool(float(self.lambda_opsd) <= 0.0)
        metrics["student_tokens"] = str(self.student_tokens)
        metrics["teacher_format_constraint"] = bool(self.teacher_format_constraint)
        metrics["opsd_skipped_long"] = int(skipped_long)
        metrics["rollout_mean_tokens"] = rollout_token_total / max(1, rollout_count)
        metrics["divergence"] = self.divergence
        metrics["beta"] = float(self.beta)
        metrics["grad_norm"] = sum(grad_norms) / max(1, len(grad_norms))
        metrics["lr"] = sum(lr_values) / max(1, len(lr_values))
        metrics["train.n_steps"] = int(metrics.get("batches", 0))
        metrics["active_adapter"] = lora.get_active_adapter_name()
        if "v31" in self.cfg:
            metrics.update(
                num_total_tokens=supervised_tokens, supervised_examples=supervised_examples,
                skipped_unsupervised=len(train_examples) * max(1, epochs) - supervised_examples,
                rollout_completion_tokens=rollout_token_total, opsd_effective_examples=rollout_count,
            )
        if eligibility is not None or protocol.get("version") == "v4":
            metrics.update(
                gate_scope=self.gate_scope, opsd_applied=rollout_count > 0,
                opsd_skipped_scope=skipped_scope, opsd_skipped_quality=skipped_quality,
                rollout_sampled_examples=sampled_count, rollout_completion_tokens=sampled_tokens,
                opsd_effective_tokens=rollout_token_total,
                rollout_mean_tokens=sampled_tokens / max(1, sampled_count),
            )
        if v7:
            v7_prefix.summarize(metrics)
        elif context is not None:
            if (sum(metrics["v6_selected"]) != sampled_count
                    or sum(metrics["v6_rollout_tokens"]) != sampled_tokens
                    or sum(metrics["v6_effective"]) != rollout_count):
                raise RuntimeError("Mismatch between controlled_v6 decisions and measured OPSD usage")
        if diagnostics is not None:
            metrics.update(diagnostics.result(rollout_count))
        return metrics


def _gold_rollout_ids(tokenizer: Any, gold: str) -> List[int]:
    """Encode a fixed gold string as continuation tokens (off-policy span)."""
    ids = tokenizer(str(gold), add_special_tokens=False)["input_ids"]
    return [int(x) for x in ids]


def _example_golds(ex: Example) -> List[str]:
    golds = [str(x) for x in (ex.outputs or []) if str(x)]
    if not golds:
        golds = [str(ex.output if ex.output is not None else "")]
    return golds


def _pick_nearest_gold(pred: str, golds: Sequence[str]) -> str:
    """Highest Token F1 vs rollout; ROUGE-L breaks ties; first gold wins remaining ties."""
    if len(golds) == 1:
        return golds[0]
    return _nearest_gold_with_f1(pred, golds)[0]


def _nearest_gold_with_f1(pred: str, golds: Sequence[str]) -> tuple[str, float]:
    best_gold = golds[0]
    best_f1 = token_f1(pred, golds[0])
    if len(golds) == 1:
        return best_gold, best_f1
    best_rouge = rouge_l_fscore(pred, golds[0])
    for gold in golds[1:]:
        f1 = token_f1(pred, gold)
        if f1 > best_f1:
            best_gold = gold
            best_f1 = f1
            best_rouge = rouge_l_fscore(pred, gold)
        elif f1 == best_f1:
            rouge = rouge_l_fscore(pred, gold)
            if rouge > best_rouge:
                best_gold = gold
                best_rouge = rouge
    return best_gold, best_f1


def _encode_supervised(model: Any, tokenizer: Any, ins: str, inp: str, target: str, max_len: int):
    return build_supervised_labels(
        tokenizer,
        ins,
        inp,
        str(target),
        max_len=max_len,
        min_target_tokens=int(model.cfg.min_target_tokens_for_loss),
        mask_eos_token_in_labels=bool(model.cfg.mask_eos_token_in_labels),
        mask_all_special_tokens_in_labels=bool(model.cfg.mask_all_special_tokens_in_labels),
        labeling_mode=str(model.cfg.train_labeling_mode),
        completion_only_response_template=str(model.cfg.completion_only_response_template),
    )


def _has_supervised(labels: List[int]) -> bool:
    return any(int(v) != -100 for v in labels)


def _batch_examples(examples: List[Example], batch_size: int):
    bs = max(1, int(batch_size))
    for i in range(0, len(examples), bs):
        yield examples[i : i + bs]
