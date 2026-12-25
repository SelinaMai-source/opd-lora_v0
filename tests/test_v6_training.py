"""Small CPU training passes with dropout and the real deferred JSD backward."""
from contextlib import ExitStack
import random
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from baselines.basic_baselines.ce_opsd.method import CeOpsdMethod, _controlled_call
from core.data import Example


class ControlledTrainingTests(unittest.TestCase):
    def run_stage(self, method, *, quality=True, gate=1., draws=3):
        sources = ["task_a", "task_b", None, "task_a", "task_b", "task_a"]
        lengths = [3, 3, 3, 1024, 2, 1023]
        model = nn.Module()
        model.w = nn.Parameter(torch.tensor([.1, -.2, .3]))
        optimizer = torch.optim.SGD(model.parameters(), lr=.01)
        ce_masks, teachers = [], []

        def forward(ids, mask):
            if not torch.is_grad_enabled():
                teachers.append(len(ids))
                return torch.zeros(*ids.shape, 3)
            if (ids[:, 0] == 2).all():  # CE input marker
                ce_masks.append(nn.functional.dropout(torch.ones(64), p=.3))

            def student(x):
                return nn.functional.dropout(x, p=.25) * model.w

            return checkpoint(student, mask.unsqueeze(-1).float(), use_reentrant=False)

        def rollout(prompts, **kwargs):
            # Auxiliary work may consume any number of draws before returning.
            random.random()
            np.random.rand(draws)
            torch.rand(draws)
            return [[1, 1] for _ in prompts]

        def encode(_model, _tok, _task, inp, target, max_len):
            n = lengths[int(inp)]
            return SimpleNamespace(full_ids=[2] * n, labels=[-100] * (n-1) + [1 if target == "yes" else 0])

        def update():
            optimizer.step()
            optimizer.zero_grad()
            return {}

        tok = Mock(pad_token_id=0, return_value={"input_ids": [0]})
        tok.decode.return_value = "yes" if quality else "unrelated"
        wrapper = SimpleNamespace(model=model, tokenizer=tok, device="cpu",
                                  cfg=SimpleNamespace(max_seq_len=2048, gen_max_new_tokens=64),
                                  sample_rollouts=rollout, forward_logits=forward)
        lora = SimpleNamespace(peft_model=model, get_active_adapter_name=lambda: "default", step_adapter=update)
        learner = CeOpsdMethod({"v31": {"version": "v4", "policy": "fixed_sddr"},
                                "opsd": {"gate_scope": "compat_replay", "rollout_temperature": .5},
                                "ce_opsd": {"lambda_opsd": 0. if method == "C" else .2}})
        learner.v6_context = dict(method=method, seed=456, stage=7, sources=sources,
                                  gates={"task_a": gate, "task_b": gate})
        learner._opsd_eligible = [method != "C" and x is not None for x in sources]
        examples = [Example("t", str(i), "yes", ["yes", "no"]) for i in range(len(sources))]
        with ExitStack() as stack:
            for path in ("ce_opsd.method.format_for_infer", "opsd.method.format_for_infer",
                         "opsd.method.format_for_teacher"):
                stack.enter_context(patch("baselines.basic_baselines." + path, return_value="prompt"))
            stack.enter_context(patch("baselines.basic_baselines.ce_opsd.method._encode_supervised", encode))
            result = learner.train_presentations(train_examples=examples, model=wrapper, lora=lora,
                                                 lr=.01, epochs=1, batch_size=2)
        self.assertEqual(result["train.n_steps"], 3)
        self.assertEqual(result["supervised_examples"], 6)
        self.assertEqual(result["teacher_calls"], len(teachers))
        self.assertEqual(result["opsd_effective_examples"], sum(teachers))
        self.assertEqual(result["rollout_completion_tokens"], 2 * result["rollout_sampled_examples"])
        self.assertEqual(result["v6_lengths"], lengths)
        return result, torch.stack(ce_masks), model.w.detach()

    def test_shared_ce_rng_and_stage_reproduction(self):
        c, mask_c, _ = self.run_stage("C")
        d, mask_d, w = self.run_stage("D")
        repeat, mask_r, w_r = self.run_stage("D", draws=509)
        self.assertEqual(c["teacher_calls"], 0)
        self.assertEqual(c["rollout_sampled_examples"], 0)
        self.assertEqual(d["v6_selected"], [True, True, False, False, True, True])
        self.assertEqual(d["teacher_calls"], 2)
        self.assertEqual(d["opsd_effective_examples"], 4)
        self.assertEqual(c["v6_reference_indices"], d["v6_reference_indices"])
        self.assertTrue(torch.equal(mask_c, mask_d) and torch.equal(mask_c, mask_r))
        self.assertEqual(d["train.loss"], repeat["train.loss"])
        self.assertTrue(torch.equal(w, w_r))

    def test_one_representative_per_source_no_retry_after_quality_failure(self):
        s, _, _ = self.run_stage("S", quality=False)
        m, _, _ = self.run_stage("M")
        off, _, _ = self.run_stage("M+", gate=0.)
        self.assertEqual(s["v6_selected"], m["v6_selected"])
        self.assertEqual(s["rollout_sampled_examples"], 2)
        self.assertEqual(s["opsd_skipped_quality"], 2)
        self.assertEqual(s["teacher_calls"], 0)
        self.assertEqual(m["opsd_effective_examples"], 2)
        self.assertFalse(m["v6_selected"][3])  # 1024 is already too long.
        self.assertEqual(off["rollout_sampled_examples"], 0)
        self.assertEqual(off["teacher_calls"], 0)

    def test_rng_restores_on_error(self):
        ctx = {"seed": 456, "stage": 2}
        py, np_state, state = random.getstate(), np.random.get_state(), torch.random.get_rng_state()

        def fail():
            random.random()
            np.random.rand()
            torch.rand(9)
            raise RuntimeError("test failure")

        with self.assertRaisesRegex(RuntimeError, "test failure"):
            _controlled_call(ctx, "rollout", 1, "cpu", fail)
        self.assertEqual(random.getstate(), py)
        np.testing.assert_equal(np.random.get_state(), np_state)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), state))
