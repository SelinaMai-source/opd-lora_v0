"""CPU contracts for the Phase 0 sampler, gate and shared training path."""
import math
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from baselines.basic_baselines.ce_opsd.method import _nearest_gold_with_f1
from core.data import Example, Segment
from core.models.base_model import HFCausalLMBackbone
from methods.opsd import apply_example_gates, rollout_gate
from methods.v4_replay import V4Replay, sddr_probabilities


def method(policy="fixed_sddr", scope="compat_replay", weight=0.2):
    return V4Replay({
        "v31": dict(version="v4", policy=policy, target_rho=0.2, seed=456,
                    stream="instrdialog", perturbation=0.0),
        "replay": dict(buffer_k=10, monitor="train_holdout", holdout_n=5, holdout_seed=456),
        "opsd": dict(gate_scope=scope, rollout_temperature=0.5),
        "ce_opsd": dict(lambda_opsd=weight),
    })


def stage(sid, label="yes"):
    fit = [Example(f"task {sid}", str(i), label) for i in range(50)]
    return Segment(sid, str(sid), fit, [Example("unseen", "nope", "eval")])


def mix(m, seg):
    return m._training_examples(segment=seg, model=None, lora=None)


class SDDRTests(unittest.TestCase):
    def test_probability_mixture_and_fallback(self):
        ids, drops = [2, 7], {2: 0.0, 7: 0.2}
        p = sddr_probabilities(ids, drops, {2}, tau=0.1, epsilon=0.25)
        self.assertAlmostEqual(p[0], 0.25 + 0.75 / (1 + math.exp(2)))
        self.assertAlmostEqual(sum(p), 1.0)
        self.assertEqual(sddr_probabilities(ids, {}, {2}, tau=0.1, epsilon=0.25),
                         [0.625, 0.375])
        self.assertEqual(sddr_probabilities(ids, drops, set(), tau=1e-10, epsilon=1.0),
                         [0.0, 1.0])
        for tau, eps in [(0.0, 0.2), (0.1, -0.1), (1, 1.1), (math.nan, 0.1)]:
            with self.assertRaises(ValueError):
                sddr_probabilities(ids, drops, {7}, tau=tau, epsilon=eps)

    def test_shared_fixed56_plans_and_distinct_before_repetition(self):
        plans = []
        for policy in ("fixed_random", "fixed_compat_uniform", "fixed_sddr"):
            m = method(policy, "all", 0.0)
            for i in range(3):
                mixed = mix(m, stage(i))
                self.assertEqual(len(mixed), 45 if i == 0 else 56)
                self.assertNotIn(True, m._opsd_eligible)
                log = m._last_replay_log
                self.assertEqual(log["replay_repeated"], int(i == 1))
                self.assertFalse(m._last_audit["holdout_in_train"])
                self.assertFalse(m._last_audit["holdout_in_memory"])
                ids = log["replay_example_sha256"]
                self.assertEqual(len(set(ids)), min(11, i * 10))
                m._memories.append(m._current_memory)
            plans.append([log[key] for key in
                          ("current_plan_sha256", "memory_plan_sha256", "replay_insertion_positions")])
        self.assertEqual(plans, [plans[0]] * 3)

    def test_fit_only_shape_and_compatibility_gate(self):
        with patch("baselines.basic_baselines.ce_opsd_replay.method._score_task_aware",
                   side_effect=AssertionError("score type accessed")):
            for scope in ("compat_replay", "current_compat_replay", "all"):
                m = method(scope=scope)
                mix(m, stage(0, "yes"))
                self.assertEqual(sum(m._opsd_eligible), 0 if scope == "compat_replay" else 45)
                m._memories.append(m._current_memory)
                mix(m, stage(1, "a much longer generated answer"))
                m._memories.append(m._current_memory)
                m._forgetting_by_segment = {0: 0.0, 1: 0.6}
                m.on_eval_end({"extra": {"forgetting_by_segment": [
                    {"segment_id": 0, "forgetting": 0.9}]}})
                mixed = mix(m, stage(2))
                log = m._last_replay_log
                self.assertEqual(log["compatible_task_ids"], [0])
                self.assertEqual(log["sddr_degradation"], {0: 0.0, 1: 0.6})
                self.assertEqual(log["candidate_cosine_scores"], [])
                self.assertEqual(log["allocator_n_related"], 0)
                self.assertIn("incompatible_replay", log["presentation_sources"])
                for ex, keep in zip(mixed, m._opsd_eligible):
                    expected = scope == "all" or ex.instruction == "task 0" or (
                        scope == "current_compat_replay" and ex.instruction == "task 2")
                    self.assertEqual(keep, expected)

    def test_length_and_shape_from_references(self):
        m = method()
        mix(m, stage(0, "short"))
        m._memories.append(m._current_memory)
        mix(m, stage(1, "three word answer"))
        self.assertEqual(m._last_replay_log["compatible_task_ids"], [])
        m._memories.append(m._current_memory)
        mix(m, stage(2, "a four word answer"))
        self.assertEqual(m._last_replay_log["compatible_task_ids"], [])
        self.assertEqual(sum(m._opsd_eligible), 0)


class GatedOPSDTests(unittest.TestCase):
    def test_mask_and_quality(self):
        self.assertEqual(apply_example_gates([1, 2]), [1, 2])
        self.assertEqual(apply_example_gates([1, 2], [0, 1]), [2])
        for gates in ([1], [1, 0.5]):
            with self.assertRaises(ValueError):
                apply_example_gates([1, 2], gates)
        gold, score = _nearest_gold_with_f1("yes", ["no", "yes"])
        self.assertEqual((gold, score), ("yes", 1.0))
        self.assertTrue(rollout_gate("yes", gold, score))
        self.assertFalse(rollout_gate("", "", 1))
        self.assertFalse(rollout_gate("no", gold, 0))
        self.assertFalse(rollout_gate("yes no no no no", gold, 0.2))
        self.assertFalse(rollout_gate("yes", "yes no no no no", 0.2))

    def test_greedy_generation(self):
        tok = Mock(pad_token_id=0, eos_token_id=2, return_value={"input_ids": torch.tensor([[9]])})
        model = Mock(training=True)
        model.generate.return_value = torch.tensor([[9, 1, 2, 0]])
        b = SimpleNamespace(model=model, tokenizer=tok, device="cpu",
                            cfg=SimpleNamespace(max_seq_len=8, gen_max_new_tokens=3),
                            _make_generation_config=Mock())
        for temp in (0, 0.5):
            ids = HFCausalLMBackbone.sample_rollouts(b, ["prompt"], temperature=temp)
            self.assertEqual(ids, [[1, 2]])
            args = b._make_generation_config.call_args.kwargs
            self.assertEqual(args["do_sample"], temp > 0)
            self.assertEqual(args["temperature"], temp or None)

    @patch("baselines.basic_baselines.opsd.method.format_for_teacher", return_value="t")
    @patch("baselines.basic_baselines.opsd.method.format_for_infer", return_value="s")
    @patch("baselines.basic_baselines.ce_opsd.method.format_for_infer", return_value="s")
    @patch("baselines.basic_baselines.ce_opsd.method._encode_supervised",
           return_value=SimpleNamespace(full_ids=[0, 1], labels=[-100, 1]))
    def test_gates_skip_forwards_but_never_ce(self, *_):
        for scope, flags, outputs, expected in (
            ("compat_replay", [False] * 3, [], 0),
            ("compat_replay", [False, True, True], [[1], [2]], 1),
            ("compat_replay", [False, True, True], [[2], []], 0),
            ("all", [True] * 3, [[2], [1], [2]], 3),
        ):
            calls = []
            parameter = torch.tensor(1.0, requires_grad=True)

            def forward(ids, _mask):
                calls.append((len(ids), torch.is_grad_enabled()))
                return torch.stack((parameter, -parameter)).expand(*ids.shape, 2)

            tok = Mock(pad_token_id=0, return_value={"input_ids": [0]})
            tok.decode.side_effect = lambda ids, **kw: "yes" if ids == [1] else "no"
            model = SimpleNamespace(tokenizer=tok, device="cpu", forward_logits=forward,
                                    cfg=SimpleNamespace(max_seq_len=32, gen_max_new_tokens=3),
                                    sample_rollouts=Mock(return_value=outputs))
            lora = SimpleNamespace(step_adapter=Mock(return_value={}), get_active_adapter_name=lambda: "default")
            m = method(scope=scope)
            m._opsd_eligible = flags
            metrics = m.train_presentations(train_examples=stage(0).train[:3], model=model,
                                            lora=lora, lr=0.001, epochs=1, batch_size=3)
            self.assertEqual(metrics["supervised_examples"], 3)
            self.assertEqual(metrics["opsd_effective_examples"], expected)
            self.assertEqual(metrics["rollout_sampled_examples"], len(outputs))
            self.assertEqual(calls, [(3, True)] + ([(expected, True), (expected, False)] if expected else []))
            self.assertGreater(parameter.grad.abs().item(), 0)
            if outputs:
                self.assertEqual(len(model.sample_rollouts.call_args.args[0]), sum(flags))
            else:
                model.sample_rollouts.assert_not_called()
            lora.step_adapter.assert_called_once()
