"""Regression tests for v4 KPIG scoring, dropout and snapshot restoration."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

from baselines.kpig.method import KPIGMethod


class _Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.adapter = nn.Parameter(torch.tensor(2.0))
        self.dropout = nn.Dropout(0.5)
        self.calls = []

    def forward(self, input_ids, attention_mask, labels=None, return_dict=True):
        self.calls.append((self.training, torch.is_grad_enabled(), float(self.adapter.detach())))
        logits = self.dropout(self.adapter * input_ids.float())
        return SimpleNamespace(loss=logits.mean(), logits=logits)


def _encoding(tokenizer, instruction, text, target, **kwargs):
    # Removing the longest word lowers the first row's loss and raises the second.
    full = "longest" in instruction
    value = 1 if full == (text == "second") else 3
    return SimpleNamespace(full_ids=[value, 1], labels=[-100, 1])


class TestKPIG(unittest.TestCase):
    def setUp(self):
        self.kpig = KPIGMethod({"v31": {"version": "v4"}, "kpig": {"k": 1}})
        self.net = _Net()
        self.lora = SimpleNamespace(peft_model=self.net)
        cfg = SimpleNamespace(max_seq_len=16, min_target_tokens_for_loss=1,
                              mask_eos_token_in_labels=False, mask_all_special_tokens_in_labels=False,
                              train_labeling_mode="manual", completion_only_response_template="")
        self.model = SimpleNamespace(model=self.net, tokenizer=SimpleNamespace(pad_token_id=0),
                                     cfg=cfg, device="cpu", forward_logits=lambda x, m: self.net(x, m).logits)
        self.pairs = [("longest a", "first"), ("longest b", "second")]
        self.targets = ["A", "B"]

    def test_v4_ig_uses_eval_for_both_losses(self):
        rng = torch.get_rng_state()
        with patch("baselines.kpig.method.build_supervised_labels", _encoding):
            chosen = self.kpig._select_low_ig(self.model, self.pairs, self.targets)
        self.assertEqual(chosen, ([self.pairs[1]], ["B"]))
        self.assertEqual(self.net.calls, [(False, False, 2.0)] * 4)
        self.assertTrue(self.net.training)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    def test_snapshot_does_not_consume_dropout_rng_or_update_student(self):
        self.kpig._snapshot = {"adapter": torch.tensor(7.0)}
        x = torch.ones(1, 8)
        rng = torch.get_rng_state()
        y = self.kpig._snapshot_forward(self.model, self.lora, x, x)
        torch.testing.assert_close(y, torch.full_like(x, 7.0))
        self.assertFalse(y.requires_grad)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertTrue(self.net.training)
        student = self.model.forward_logits(x, x)
        self.assertTrue(student.requires_grad)
        self.assertEqual(self.net.calls, [(False, False, 7.0), (True, True, 2.0)])

    def test_restore_on_failure(self):
        self.kpig._snapshot = {"adapter": torch.tensor(7.0)}
        for training in (True, False):
            self.net.train(training)
            with patch.object(self.model, "forward_logits", side_effect=RuntimeError("failed")):
                with self.assertRaisesRegex(RuntimeError, "failed"):
                    self.kpig._snapshot_forward(self.model, self.lora, None, None)
            self.assertEqual(self.net.adapter.item(), 2.0)
            self.assertEqual(self.net.training, training)
            with patch.object(self.kpig, "_selection_ce", side_effect=RuntimeError("failed")):
                with self.assertRaisesRegex(RuntimeError, "failed"):
                    self.kpig._select_low_ig(self.model, self.pairs, self.targets)
            self.assertEqual(self.net.training, training)

    def test_legacy_scoring_path_stays_enabled(self):
        legacy = KPIGMethod({})
        with patch.object(self.model, "compute_supervised_loss", create=True,
                          return_value=(torch.tensor(1.0), {})) as score:
            legacy._select_low_ig(self.model, self.pairs, self.targets)
            self.assertEqual(score.call_count, 4)
        x = torch.ones(1, 8)
        legacy._snapshot_forward(self.model, self.lora, x, x)
        self.assertEqual(self.net.calls, [(True, False, 2.0)])
