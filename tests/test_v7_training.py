"""Controlled v7 forward checks. Synthetic inputs, real CE/JSD and optimizer."""
from contextlib import contextmanager
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from baselines.basic_baselines.ce_opsd import method
from core.data import Example
from methods.v7_prefix import prefix_difference, trim_continuation


class Tokenizer:
    pad_token_id = 0
    eos_token_id = 2
    labels = {5: "yes", 6: "no", 7: "other", 8: "wrong"}

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(self.labels[i] for i in ids if i in self.labels)

    def __call__(self, text, **kw):
        return {"input_ids": {"prompt": [3], "privileged": [4, 4]}[text]}


def encode(model, tok, ins, inp, target, limit):
    length = int(inp)
    marker = 5 if target == "yes" else 6
    return SimpleNamespace(full_ids=[1]*(length-2)+[marker, 2], manual_prompt_len=length-2,
                           labels=[-100]*(length-2)+[marker, 2])


class V7Training(unittest.TestCase):
    def test_encoding_and_mask_boundary(self):
        ctx = dict(seed=789, stage=17)
        with patch.object(method, "_encode_supervised", encode):
            for n in (1023, 1024):
                ex = Example("q", str(n), "yes", ["yes", "no"])
                golds, chosen, enc, idx, allowed = method.encode_v7(ctx, 4, ex, None, None, 2048)
                self.assertEqual(method.reference_index_v7(ctx, 4, ex), idx)
                self.assertEqual(chosen, golds[idx])
                self.assertEqual(allowed, n == 1023)
                initial = method.encoding_digest(enc)
                enc.labels[-2] += 1
                self.assertNotEqual(initial, method.encoding_digest(enc))
            self.assertFalse(method.encode_v7(ctx, 4, Example("q", "4", " "), None, None, 2048)[-1])

    def test_compare_prediction_histories(self):
        pair = prefix_difference([5, 2], [6, 2], 2)
        self.assertEqual(pair["first_difference"], 1)
        self.assertEqual(pair["same_history"], 1)
        self.assertTrue(pair["eos_only"] and pair["single_token"])
        self.assertEqual(pair["changed_non_eos"], 0)
        longer = prefix_difference([5, 6, 7, 2], [5, 8, 5, 6, 2], 2)
        self.assertEqual((longer["same_history"], longer["changed_non_eos"], longer["gold_extra"]),
                         (2, 2, 1))
        equal = prefix_difference([5, 2], [5, 2], 2)
        self.assertIsNone(equal["first_difference"])
        self.assertEqual(equal["same_history"], 2)
        self.assertFalse(equal["eos_only"])
        self.assertEqual(trim_continuation([5, 2, 2, 0], 2, 64), [5, 2])
        self.assertEqual(trim_continuation([5], 2, 64, complete=True), [5, 2])
        self.assertEqual(trim_continuation([5]*65, 2, 64, complete=True), [5]*64)
        self.assertEqual(trim_continuation([5]*63, 2, 64, complete=True)[-1], 2)

    def train_batch(self, code, samples):
        ctx = dict(seed=456, stage=33, method=code, selected=[code != "C+"] * 2, sources=["3", "4"])
        learner = method.CeOpsdMethod(dict(controlled_v7=True, v31=dict(version="v4", policy="fixed_sddr"),
                                          opsd=dict(gate_scope="open_replay", rollout_temperature=.5),
                                          ce_opsd=dict(lambda_opsd=0. if code == "C+" else .2)))
        learner.v7_context = ctx
        learner._opsd_eligible = [True, True]
        model = torch.nn.Module()
        model.w = torch.nn.Parameter(torch.arange(9, dtype=torch.float32) * .1)
        optimizer = torch.optim.SGD(model.parameters(), lr=.1)
        seen = dict(calls=[], teacher=[], student=[], references=[])

        def update():
            optimizer.step()
            optimizer.zero_grad()
            return {}

        @contextmanager
        def disable():
            model.disabled = True
            try:
                yield
            finally:
                model.disabled = False

        model.disabled = False
        model.disable_adapter = disable

        def forward(ids, mask):
            if model.disabled:
                self.assertFalse(torch.is_grad_enabled())
                seen["teacher"].append(ids.tolist())
                return torch.zeros(*ids.shape, 9)
            self.assertTrue(torch.is_grad_enabled())
            if ids[0, 0].item() == 3:
                seen["student"].append(ids.tolist())
            return model.w * ids.unsqueeze(-1)

        def sample(prompts, **kw):
            seen["calls"].append(prompts)
            return samples

        def teacher(tok, ins, inp, ref, **kw):
            seen["references"].append(ref)
            return "privileged"

        examples = [Example("t", "5", "yes", ["yes", "no"]), Example("z", "6", "yes")]
        wrapper = SimpleNamespace(model=model, tokenizer=Tokenizer(), device="cpu",
                                  cfg=SimpleNamespace(max_seq_len=2048, gen_max_new_tokens=64),
                                  sample_rollouts=sample, forward_logits=forward)
        lora = SimpleNamespace(peft_model=model, get_active_adapter_name=lambda: "default",
                               step_adapter=update)
        with (patch.object(method, "_encode_supervised", encode),
              patch.object(method, "format_for_infer", return_value="prompt"),
              patch("baselines.basic_baselines.opsd.method.format_for_infer", return_value="prompt"),
              patch("baselines.basic_baselines.opsd.method.format_for_teacher", teacher)):
            out = learner.train_presentations(train_examples=examples, model=wrapper, lora=lora,
                                              lr=.1, epochs=1, batch_size=2)
        self.assertEqual(out["supervised_examples"], 2)
        self.assertEqual(out["teacher_calls"], len(seen["teacher"]))
        self.assertEqual(out["student_extra_forward"], len(seen["student"]))
        if code != "C+":
            self.assertEqual(seen["calls"], [["prompt", "prompt"]])
            self.assertEqual(seen["references"], [ex.outputs[i] for ex, i in
                                                   zip(examples, out["v7_reference_indices"])])
        return out, seen, model.w.detach()

    def test_mixed_student_gold(self):
        ctx = dict(stage=33, seed=456)
        # Deliberately match a reference other than the preselected CE target.
        fixed = method.reference_index_v7(ctx, 0, Example("t", "5", "yes", ["yes", "no"]))
        token = 6 if fixed == 0 else 5
        out, seen, _ = self.train_batch("Joint", [[token, 2], [8, 7, 2]])
        self.assertEqual(seen["student"], [[[3, token, 2], [3, 5, 2]]])
        self.assertEqual(seen["teacher"], [[[4, 4, token, 2], [4, 4, 5, 2]]])
        self.assertEqual(out["generated_tokens"], 5)
        self.assertEqual(out["effective_js_tokens"], 4)
        self.assertEqual(out["teacher_tokens"], 8)
        self.assertEqual(out["effective_js_rows"], 2)
        self.assertEqual(out["quality_pass"], out["quality_reject"])
        self.assertEqual([p["mode"] for p in out["v7_prefixes"]], ["student", "gold"])

    def test_all_rejected_gold_changes_update(self):
        ce, seen, control = self.train_batch("C+", [])
        self.assertFalse(any(seen.values()))
        self.assertEqual((ce["attempted_rollouts"], ce["teacher_calls"], ce["effective_js_rows"]), (0, 0, 0))
        out, _, trained = self.train_batch("CE-Swap", [[8, 2], []])
        self.assertEqual(out["quality_reject"], 2)
        self.assertEqual(out["gold_prefix_js"], 2)
        self.assertEqual(out["teacher_calls"], 1)
        self.assertEqual(out["fallback_rate"], 1.)
        self.assertGreater(out["train.opsd"], 0)
        self.assertFalse(torch.equal(control, trained))
        for key in ("v7_reference_indices", "v7_sample_sha256", "v7_encoding_sha256"):
            self.assertEqual(ce[key], out[key])
