"""CPU checks for shuffled fit rows and training-only generation accounting."""
from contextlib import nullcontext
from dataclasses import replace
import random
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import torch

from baselines.sdft.ema import SDFTEMAMethod
from baselines.v4_external import current_pool
from baselines.v4_history import build_history
from core.data import Example, Segment
from scripts.run_v4 import config


def task(index):
    return Segment(index, "task", [Example("ask", str(i), "a", ["a", "b", "c"])
                                   for i in range(50)], [])


def cfg(name):
    return config(name, "instrdialog", 456, "fixture.json", group="baselines")


class CostTests(TestCase):
    def test_forever_and_external_order_b(self):
        state = random.getstate()
        for original, position in ((3, 0), (0, 3)):
            plans = []
            canonical = task(original)
            for stage in (canonical, replace(canonical, segment_id=position, original_segment_id=original)):
                pool, indices = current_pool(stage, cfg("sft")["v31"])
                n = 56 if stage.segment_id else 45
                self.assertEqual(len(pool.train), n)
                method = build_history(cfg("forever"))
                if stage.segment_id:
                    method.history = [Example("past", str(i), "y") for i in range(10)]
                method._train_fixed = Mock(return_value=(
                    dict(batches=(n+1)//2, supervised_examples=n), list(range(45, n))))
                result = method.train_on_segment(segment=stage, model=None, lora=None,
                                                 lr=2e-4, epochs=1, batch_size=2)
                current, replay = method._train_fixed.call_args.args[:2]
                self.assertEqual(current, pool.train[:45])
                self.assertEqual(len(replay), n - 45)
                self.assertEqual(result["holdout_indices"], indices)
                plans.append((current, indices, result["replay_log"]["memory_plan_sha256"]))
            self.assertEqual(*plans)
        self.assertEqual(state, random.getstate())

    @patch("baselines.sdft.ema.format_for_infer", return_value="prompt")
    def test_sdft_empty_attempts_and_incomplete_batch(self, _):
        method = SDFTEMAMethod(cfg("sdft"))
        lr = method.cfg["train"]["lr"]
        self.assertEqual(lr, 2e-4)
        model = SimpleNamespace(tokenizer=None, cfg=SimpleNamespace(max_seq_len=128),
                                sample_rollouts=Mock(return_value=[[], []]))
        lora = SimpleNamespace(_optimizer=SimpleNamespace(param_groups=[dict(lr=lr)]))
        args = dict(train_examples=task(0).train[:2], model=model, lora=lora, lr=lr, epochs=1, batch_size=2)
        metrics = method.train_presentations(**args)
        self.assertEqual(metrics["rollout_sampled_examples"], 2)
        self.assertEqual(metrics["distilled_examples"], 0)
        self.assertEqual(metrics["empty_rollouts"], 2)
        model.sample_rollouts.return_value = [[]]
        with self.assertRaisesRegex(ValueError, "SDFT rollout"):
            method.train_presentations(**args)

    @patch("baselines.v4_history.format_for_infer", return_value="prompt")
    def test_sers_counts_filtered_attempts_and_greedy_labels_separately(self, _):
        method = build_history(cfg("sers"))
        method.sid = 0
        method._encode = lambda rows: list(range(len(rows)))
        method._predict = lambda _, prompts: ["a"] * len(prompts)
        method._evolve = lambda *_: "b"
        tokenizer = Mock(pad_token_id=0, eos_token_id=1)
        tokenizer.return_value = dict(input_ids=torch.tensor([[0], [0]]))
        tokenizer.decode.side_effect = lambda ids, **kw: f"pseudo {int(ids[0])}" if ids[0] else ""
        model = SimpleNamespace(model=torch.nn.Linear(1, 1), tokenizer=tokenizer, device="cpu",
                                cfg=SimpleNamespace(max_seq_len=256))
        lora = SimpleNamespace(peft_model=SimpleNamespace(disable_adapter=nullcontext))
        fit = task(0).train[:45]
        # Every successful pair has a duplicate. The first stage also rejects a whole round.
        for rejected_rounds in (1, 0):
            outputs = [0] * (10 * rejected_rounds) + list(range(1, 11))
            model.model.generate = Mock(side_effect=[torch.tensor([[0, i], [0, i]]) for i in outputs])
            metrics = {}
            memory = method._memory(fit, model, lora, metrics)
            self.assertEqual(len(memory), 10)
            self.assertEqual(metrics["sers_candidates"], 10)
            self.assertEqual(metrics["rollout_sampled_examples"], 20 * (1 + rejected_rounds))
            self.assertEqual(metrics["sers_infill_sampled_examples"], metrics["rollout_sampled_examples"])
            self.assertEqual(metrics["sers_greedy_label_examples"], 22)
