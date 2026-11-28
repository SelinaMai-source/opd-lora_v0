import unittest
from collections import Counter
from unittest.mock import patch

from baselines.basic_baselines.ce_opsd_replay.method import CeOpsdReplayMethod, SegmentMemory
from baselines.inscl.matched import capacity_allocation, validate_tags
from core.continual_metrics import continual_metrics
from core.data import Example, Segment
from core.replay_budget import allocate_v31
from methods.pgdr import split_train_holdout
from methods.v31_replay import V31Replay
from scripts.backfill_history import cells, unescape
from scripts.v31_matrix import matrix


def examples(stage, count):
    return [Example(f"task-{stage}", f"example-{i}", "answer") for i in range(count)]


def get_method(policy, rho=0.2, probability=0.0):
    cfg = next(value for _, value in matrix())
    cfg["v31"].update(policy=policy, target_rho=rho, perturbation=probability)
    return V31Replay(cfg)


def stage_case(method, prior_tasks):
    method._memories = [
        SegmentMemory(sid, f"t{sid}", "strict_em", 1.0, [1.0], examples(sid, 10))
        for sid in range(prior_tasks)
    ]
    current = examples(prior_tasks, 45)
    method._current_memory = SegmentMemory(prior_tasks, "current", "strict_em", 1.0, [1.0], current[:10])
    method._forgetting_by_segment = {i: 0.2 if i == 0 else 0.0 for i in range(prior_tasks)}
    return Segment(prior_tasks, "current", current, []), current


class V31Controls(unittest.TestCase):
    def test_fixed56_counts(self):
        for method, rho, replay, current in [
            ("fixed_none", 0, 0, 56),
            ("fixed_random", 0.10, 6, 50), ("fixed_pgdr", 0.10, 6, 50),
            ("fixed_random", 0.20, 11, 45), ("fixed_pgdr", 0.20, 11, 45),
            ("fixed_random", 0.40, 22, 34), ("fixed_pgdr", 0.40, 22, 34),
        ]:
            with self.subTest(policy=method, rho=rho):
                self.assertEqual(allocate_v31(fit_count=45, history_count=0, policy=method, rho=rho), (45, 0, 0, 0))
                actual = get_method(method, rho)
                stage, fit = stage_case(actual, 1)
                batch = actual._mix_current_and_replay(stage, fit)
                self.assertEqual(len(batch), 56)
                self.assertEqual(sum(ex.instruction == "task-1" for ex in batch), current)
                self.assertEqual(actual._last_replay_log["n_replay_actual"], replay)
                self.assertEqual(actual._last_replay_log["replay_repeated"], max(0, replay - 10))

    def test_shared_memory_and_current_plans(self):
        replay_ids = []
        plans = []
        for method_name in ("fixed_random", "fixed_pgdr"):
            method = get_method(method_name)
            stage, fit = stage_case(method, 2)
            with patch("baselines.basic_baselines.ce_opsd_replay.method._frozen_instruction_embed", return_value=[1.0]):
                method._current_memory = method._build_memory(stage, None, None, fit)
            mixed = method._mix_current_and_replay(stage, fit)
            logs = method._last_replay_log
            plans.append((logs["current_ids"], logs["memory_ids"], [ex.input for ex in mixed if ex.instruction == "task-2"]))
            replay_ids.append({(ex.instruction, ex.input) for ex in mixed if ex.instruction != "task-2"})
        self.assertEqual(plans[0], plans[1])
        self.assertTrue(replay_ids[0] <= {(ex.instruction, ex.input) for t in range(2) for ex in examples(t, 10)})

    def test_single_pools_and_perturbation(self):
        import random

        for method_name, pool in (("related_only", "n_related"), ("degraded_only", "n_degraded")):
            method = get_method(method_name)
            stage, fit = stage_case(method, 2)
            method._mix_current_and_replay(stage, fit)
            self.assertEqual(method._last_replay_log[pool], 11)
        for prior in (1, 2):
            control = CeOpsdReplayMethod(next(matrix())[1])
            stage, fit = stage_case(control, prior)
            random.seed(456)
            expected = control._mix_current_and_replay(stage, fit)
            method = get_method("perturb")
            stage, fit = stage_case(method, prior)
            random.seed(456)
            self.assertEqual(method._mix_current_and_replay(stage, fit), expected)
            self.assertEqual(method._last_replay_log["allocator_n_related"], 6)
        for probability, count in ((0.25, 3), (0.50, 6)):
            method = get_method("perturb", probability=probability)
            stage, fit = stage_case(method, 2)
            method._mix_current_and_replay(stage, fit)
            self.assertEqual(method._last_replay_log["replacement_actual"], count)

    def test_split_and_seed_extension(self):
        fit, hold, _ = split_train_holdout(examples(0, 50), segment_id=0, seed=456)
        self.assertEqual((len(fit), len(hold)), (45, 5))
        self.assertEqual(set(e.input for e in fit) & set(e.input for e in hold), set())
        entries = [entry for entry, _ in matrix()]
        self.assertEqual(Counter(e["stage"] for e in entries), {1: 36, 2: 62})
        extra = [e for e in entries if e["seed"] in {2024, 2025}]
        self.assertEqual(len(extra), 8)
        for entry in extra:
            self.assertTrue(any(e["method_id"] == entry["method_id"] and
                                e["training_protocol_id"] == entry["training_protocol_id"] and
                                e["seed"] == 456 for e in entries))

    def test_accuracy_and_history_escaping(self):
        result = continual_metrics({0: 0.2, 1: 0.8, 2: 0.9}, {0: 0.6, 1: 0.5, 2: 0.9}, [0, 1, 2])
        self.assertAlmostEqual(result["historical_accuracy"], 0.5)
        self.assertAlmostEqual(result["learning_accuracy"], 2 / 3)
        self.assertAlmostEqual(result["bwt"], -0.05)
        self.assertIsNone(continual_metrics({0: 0.4}, {0: 0.4}, [0])["bwt"])
        self.assertIsNone(continual_metrics({0: 0.4}, {0: 0.4}, [0], sequential=False)["learning_accuracy"])
        self.assertEqual(cells(r"|a\|b|c\_d<br>|"), [r"a\|b", r"c\_d<br>"])
        self.assertEqual(unescape(r"a\_b\+c"), "a_b+c")

    def test_inscl_capacities_and_tags(self):
        self.assertEqual(capacity_allocation(11, {0: 1.0, 1: 0.0}, {0: 10, 1: 10}), {0: 10, 1: 1})
        self.assertEqual(capacity_allocation(5, {0: 0.0, 1: 0.0}, {0: 10, 1: 10}), {0: 3, 1: 2})
        self.assertTrue(validate_tags('[{"tag":"tag","explanation":"description"}]'))
        with self.assertRaises(ValueError):
            validate_tags('[{"tag":"tag"}]')
