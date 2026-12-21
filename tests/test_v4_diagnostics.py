"""CPU checks for opt-in v4 batch gradients and per-presentation diagnostics."""
from contextlib import ExitStack
import json
import math
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from baselines.basic_baselines.ce_opsd.method import CeOpsdMethod
from core.data import Example
from methods.v4_diagnostics import Diagnostics, backward_with_cosine, mean_entropy


class GradientTests(unittest.TestCase):
    def test_exact_split_with_missing_coordinates_and_accumulation(self):
        model = nn.Module()
        model.lora_a = nn.Parameter(torch.tensor([1., 2.]))
        model.lora_b = nn.Parameter(torch.tensor([3.]))
        model.lora_c = nn.Parameter(torch.tensor([4.]))
        model.lora_d = nn.Parameter(torch.tensor([5.]))
        model.lora_unused = nn.Parameter(torch.tensor([8.]))
        a, b, c, d, unused = model.parameters()

        def losses():
            ce = (a * torch.tensor([3., -4.])).sum() + 5 * b.sum() + 2 * c.sum()
            opsd = 0.2 * ((a * torch.tensor([-10., 20.])).sum() + 15 * d.sum())
            return ce, opsd

        a.grad = torch.ones_like(a)
        ce, weighted = losses()
        (ce + weighted).backward()
        expected = [p.grad for p in model.parameters()]
        model.zero_grad(set_to_none=True)
        a.grad = torch.ones_like(a)
        result = backward_with_cosine(*losses(), model)
        for p, target in zip(model.parameters(), expected):
            torch.testing.assert_close(p.grad, target)
        self.assertIsNone(unused.grad)
        self.assertAlmostEqual(result["ce_gnorm"], math.sqrt(54), places=5)
        self.assertAlmostEqual(result["opsd_gnorm"], math.sqrt(29), places=5)
        self.assertAlmostEqual(result["cosine"], -22 / math.sqrt(54 * 29), places=5)

    def test_undefined_cosine_and_empty_groups(self):
        model = nn.Module()
        model.lora_a = nn.Parameter(torch.tensor([1.]))
        result = backward_with_cosine(model.lora_a.sum(), (model.lora_a * 0.).sum(), model)
        self.assertIsNone(result["cosine"])
        metrics = Diagnostics(["current"]).result(0)
        self.assertTrue(all(v is None for k, v in metrics.items() if k.startswith("diag.")))
        self.assertEqual(metrics["diagnostics"]["gradient_probes"], [])
        self.assertAlmostEqual(mean_entropy(torch.zeros(19, 10)), math.log(10), places=6)

    def test_cosine_statistics_exclude_zero_norms(self):
        d = Diagnostics([])
        d.probes = [dict(ce_gnorm=1., opsd_gnorm=0. if c is None else 3., cosine=c)
                    for c in [-0.5, 0.9, None]]
        stats = d.result(0)
        self.assertAlmostEqual(stats["diag.grad_cos_mean"], 0.2)
        self.assertEqual(stats["diag.grad_cos_neg_frac"], 0.5)
        self.assertEqual(stats["diag.ce_gnorm_mean"], 1.)
        self.assertEqual(stats["diag.opsd_gnorm_mean"], 2.)


class ToyAdapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.lora_a = nn.Parameter(torch.tensor([0.7, -0.6, 0.1]))
        self.lora_b = nn.Parameter(torch.tensor([-0.1, 0.5, 0.3]))

    def forward(self, ids, mask):
        if not torch.is_grad_enabled():
            # Uniform teacher with known entropy.
            return torch.zeros(*ids.shape, 3)

        def student(x):
            return (nn.functional.dropout(x, p=.25) * self.lora_a + self.lora_b)

        return checkpoint(student, mask.unsqueeze(-1).float(), use_reentrant=False)


class TrainingTests(unittest.TestCase):
    def run_step(self, enabled, *, policy="fixed_sddr", scope="all", **options):
        torch.manual_seed(123)
        network = ToyAdapter()
        optimizer = torch.optim.AdamW(network.parameters(), lr=.01)
        tok = Mock(pad_token_id=0, return_value={"input_ids": [0]})
        tok.decode.side_effect = lambda ids, **kw: {1: "yes", 2: "no", 3: "a b c d e"}[ids[0]]
        model = SimpleNamespace(model=network, tokenizer=tok, device="cpu",
                                cfg=SimpleNamespace(max_seq_len=32, gen_max_new_tokens=3),
                                sample_rollouts=Mock(return_value=[[], [1], [2, 2], [3]]),
                                forward_logits=network)
        lora = SimpleNamespace(peft_model=network, get_active_adapter_name=lambda: "default",
                               step_adapter=Mock(side_effect=lambda: optimizer.step() or {}))
        m = CeOpsdMethod(dict(v31=dict(policy=policy, version="v4"),
                              opsd=dict(gate_scope=scope, log_diagnostics=enabled, **options),
                              ce_opsd=dict(lambda_opsd=0. if policy == "sft" else .2)))
        external = policy in {"sft", "opsd"}
        if not external:
            m._opsd_eligible = [True] * 4
            m._last_replay_log = dict(presentation_sources=[
                "current", "compatible_replay", "incompatible_replay", "current",
            ])
        rows = [Example("task", str(i), "yes", ["alt", "yes"] if external else ["yes"])
                for i in range(4)]
        with ExitStack() as stack:
            for name in ("ce_opsd.method.format_for_infer", "opsd.method.format_for_infer",
                         "opsd.method.format_for_teacher"):
                stack.enter_context(patch("baselines.basic_baselines."+name, return_value="prompt"))
            encode = stack.enter_context(patch("baselines.basic_baselines.ce_opsd.method._encode_supervised",
                                               return_value=SimpleNamespace(full_ids=[0, 1], labels=[-100, 1])))
            if external:
                stack.enter_context(patch("baselines.basic_baselines.ce_opsd.method.random.choice",
                                          side_effect=AssertionError("unexpected global draw")))
            metrics = m.train_presentations(train_examples=rows, model=model, lora=lora, lr=.01,
                                            epochs=1, batch_size=len(rows))
            self.assertTrue(all(c.args[4] == "yes" for c in encode.call_args_list))
        lora.step_adapter.assert_called_once()
        return metrics, list(network.parameters()), torch.get_rng_state()

    def test_checkpointed_dropout_matches_joint_update_and_source_mapping(self):
        baseline, parameters, rng = self.run_step(False)
        metrics, measured, next_rng = self.run_step(True)
        self.assertNotIn("diagnostics", baseline)
        torch.testing.assert_close(rng, next_rng)
        for a, b in zip(parameters, measured):
            torch.testing.assert_close(a.grad, b.grad)
            torch.testing.assert_close(a, b)
        json.dumps(metrics, allow_nan=False)
        diagnostic = metrics["diagnostics"]
        self.assertEqual(len(diagnostic["gradient_probes"]), 1)
        self.assertIsNotNone(metrics["diag.grad_cos_mean"])
        groups = diagnostic["by_source"]
        self.assertEqual(groups["current"]["n_presented"], 2)
        for index, source in enumerate(("compatible_replay", "incompatible_replay", "current"), 1):
            sample, = groups[source]["samples"]
            self.assertEqual(sample["presentation_index"], index)
            self.assertEqual(sample["tokens"], 2 if index == 2 else 1)
            self.assertAlmostEqual(sample["teacher_entropy"], math.log(3), places=6)
            self.assertGreater(sample["student_entropy"], 0)
            self.assertEqual(sample["jsd"], metrics[f"diag.opsd_{source}_mean"])
        self.assertAlmostEqual(sum(g["samples"][0]["jsd"] for g in groups.values()) / 3,
                               metrics["train.opsd"], places=6)

    def test_quality_gate_options_reach_training(self):
        strict, _, _ = self.run_step(True, scope="current_compat_replay")
        self.assertEqual(strict["opsd_effective_examples"], 1)
        self.assertIsNone(strict["diag.opsd_incompatible_replay_mean"])
        loose, _, _ = self.run_step(True, scope="current_compat_replay",
                                    require_positive_f1=False, short_answer_max_words=8)
        self.assertEqual(loose["opsd_effective_examples"], 3)
        self.assertIsNotNone(loose["diag.opsd_incompatible_replay_mean"])

    def test_external_labels_do_not_redraw(self):
        for policy in ("sft", "opsd"):
            self.run_step(False, policy=policy)
