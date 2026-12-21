"""Budget, drift-clock and pseudo-replay tests with tiny CPU stand-ins."""
from contextlib import nullcontext
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch
import random

import torch

from baselines.v4_history import _DriftClock, _mask, _sliced_distance, build_history
from core.data import Example, Segment
from methods.pgdr import split_train_holdout


def history(name):
    return build_history({"replay": {"buffer_k": 10},
                          "v31": {"target_rho": 0.2, "stream": "instrdialog", "seed": 456,
                                  "policy": name, "version": "v4"}})


def stage(sid):
    rows = [Example("task", f"input {sid}-{i}", str(i % 2)) for i in range(50)]
    return Segment(sid, str(sid), rows, [Example("hidden", "never", "inspect")])


class TinyModel:
    def __init__(self):
        self.cfg = SimpleNamespace(max_seq_len=16, gen_max_new_tokens=4)
        self.tokenizer = SimpleNamespace(pad_token_id=0)
        self.device = "cpu"
        self.parameter = torch.tensor(0.1, requires_grad=True)
        self.steps = 0

    def forward_logits(self, ids, mask):
        return torch.stack((self.parameter, -self.parameter)).expand(*ids.shape, 2)

    def get_active_adapter_name(self):
        return "default"

    def trainable_parameters(self):
        return [self.parameter]

    def step_adapter(self):
        self.steps += 1
        with torch.no_grad():
            self.parameter.sub_(0.01 * self.parameter.grad)
            self.parameter.grad = None
        return {"lora_param_delta_l2": 0.1, "grad_norm": 1.0}


class HistoryTests(TestCase):
    def test_drift_clock_and_strength(self):
        clock = _DriftClock(2)
        clock.advance(1)
        self.assertFalse(clock.due())
        clock.advance(1)
        self.assertTrue(clock.due())
        self.assertFalse(clock.due())
        self.assertAlmostEqual(clock.beta, 1)
        clock.advance(100)
        self.assertEqual(clock.beta, 3.0)

    @patch("baselines.basic_baselines.ce_opsd.method._encode_supervised",
           return_value=SimpleNamespace(full_ids=[0, 1], labels=[-100, 1]))
    def test_fixed_56_and_train_only_history(self, _encode):
        plans = []
        for policy in ("forever", "sers"):
            model = TinyModel()
            method = history(policy)
            if policy == "sers":
                method._features = lambda _, rows: torch.arange(len(rows) * 4).float().reshape(-1, 4)
                method._memory = lambda fit, *_: [Example("synthetic", x.input + "!", "prediction")
                                                   for x in fit[:10]]
            for sid in range(2):
                task = stage(sid)
                fit, hold, indices = split_train_holdout(task.train, segment_id=sid, seed=456)
                result = method.train_on_segment(segment=task, model=model, lora=model,
                                                 lr=2e-4, epochs=1, batch_size=2)
                self.assertEqual(result["holdout_indices"], indices)
                self.assertTrue(all(row not in hold + task.eval for row in method.history))
                self.assertEqual(result["presentations"], 56 if sid else 45)
                self.assertEqual(result["batches"], 28 if sid else 23)
                self.assertEqual(result["memory_size"], 10 * (sid + 1))
                self.assertEqual(result["n_replay"], 11 if sid else 0)
            self.assertEqual(model.steps, 51)
            log = result["replay_log"]
            self.assertEqual(len(set(log["replay_insertion_positions"])), 11)
            self.assertEqual(log["replay_repeated"], 1)
            plans.append(log["current_plan_sha256"])
            if policy == "forever":
                self.assertEqual(result["forever_events"][0]["current_steps"], 4)
                self.assertTrue(result["forever_events"][-1]["final"])
                self.assertEqual(sum(e["samples"] for e in result["forever_events"]), 11)
                self.assertGreater(result["anchor_loss"], 0)
            else:
                self.assertTrue(0.15 < result["lambda_reg"] <= 0.60)
                self.assertGreater(result["sers_regularizer"], 0)
                self.assertTrue(all(row.instruction == "synthetic" for row in method.history))
        self.assertEqual(plans[0], plans[1])

    def test_distance_and_mask(self):
        features = torch.eye(5)
        self.assertEqual(_sliced_distance(features, features, 42), 0)
        self.assertGreater(_sliced_distance(features, -features, 42), 0)
        self.assertIn("____", _mask("London", random.Random(1)))
        self.assertIn("not", _mask("never not a chance", random.Random(1)))

    @patch("baselines.v4_history._cluster_indices", return_value=list(range(10)))
    @patch("baselines.v4_history.format_for_infer", return_value="prompt")
    def test_label_evolution_and_training_mode(self, *_):
        method = history("sers")
        method.sid = 0
        fit, _, _ = split_train_holdout(stage(0).train, segment_id=0, seed=456)
        model = SimpleNamespace(model=torch.nn.Linear(1, 1), tokenizer=None)
        lora = SimpleNamespace(peft_model=SimpleNamespace(disable_adapter=nullcontext))
        method._infill = Mock(return_value=[Example("task", f"pseudo {i}", "") for i in range(20)])
        method._encode = Mock(return_value=None)
        method._predict = Mock(side_effect=[["same"] * 10, ["same"] * 8 + ["different"] * 2])
        method._evolve = Mock(return_value="evolved")
        metrics = {}
        rows = method._memory(fit, model, lora, metrics)
        self.assertEqual([x.output for x in rows], ["same"] * 8 + ["evolved"] * 2)
        self.assertEqual(metrics["sers_evolved"], 2)
        self.assertTrue(model.model.training)
