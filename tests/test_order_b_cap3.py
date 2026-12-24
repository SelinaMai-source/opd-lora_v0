"""Sampling contracts independent of model loading."""
import unittest

from core.data import Example, Segment
from methods.v4_replay import V4Replay, stage_task_cap


def sampler(seed, cap, method="sddr_replay"):
    cfg = dict(v31=dict(version="v4", method_id=method, policy="fixed_sddr",
                       seed=seed, perturbation=0., stream="instrdialogpp", target_rho=.2),
               replay=dict(monitor="train_holdout", holdout_n=5, holdout_seed=456,
                           buffer_k=10, sddr_task_cap=cap),
               opsd=dict(gate_scope="compat_replay"), ce_opsd=dict(lambda_opsd=.2))
    return V4Replay(cfg)


def simulate(seed, cap):
    model = sampler(seed, cap)
    result = []
    for i in range(38):
        seg = Segment(i, f"stage{i}", [Example(f"task {i}", str(j), "yes") for j in range(50)],
                      [Example("eval", "never used", "test")], original_segment_id=37-i)
        model._forgetting_by_segment = {j: float(j == 0) for j in range(i)}
        model._training_examples(segment=seg, model=None, lora=None)
        result.append(model._last_replay_log)
        model._memories.append(model._current_memory)
    return result


class TestCap(unittest.TestCase):
    def test_cap_validation(self):
        for cap in (-1, 0, 1.2, True, "3"):
            with self.assertRaises(ValueError):
                sampler(42, cap)
        with self.assertRaises(ValueError):
            sampler(42, 3, "sddr_ce")
        self.assertEqual([stage_task_cap(3, 0 if not i else 11, i) for i in range(6)],
                         [0, 11, 6, 4, 3, 3])

    def test_cap_and_fixed_plan(self):
        for seed in (456, 789, 42):
            original, capped = simulate(seed, None), simulate(seed, 3)
            self.assertEqual(capped, simulate(seed, 3))
            self.assertEqual(sum(l["n_replay"] for l in capped), 407)
            self.assertEqual(sum((l["presentations"]+1)//2 for l in capped), 1059)
            for i,(a,b) in enumerate(zip(original, capped)):
                for field in ("current_ids", "memory_ids", "replay_insertion_positions",
                              "sddr_initial_probabilities", "compatible_task_ids"):
                    self.assertEqual(a[field], b[field])
                self.assertEqual(b["n_replay"], 11 if i else 0)
                self.assertEqual(b["sddr_cap_relaxed"], i in {1,2,3})
                self.assertEqual(len(set(b["replay_example_sha256"])), min(i*10,11))
                self.assertLessEqual(max(b["replay_task_counts"].values(), default=0),
                                     [0,11,6,4][i] if i<4 else 3)
                self.assertGreaterEqual(len(b["replay_task_counts"]), min(i,4))
                self.assertEqual(b["replay_repeated"], int(i==1))
                self.assertEqual(b["n_scope_eligible"], b["n_replay"])
                changed = [j for j, pair in enumerate(zip(a["replay_example_sha256"],
                                                          b["replay_example_sha256"])) if pair[0]!=pair[1]]
                self.assertEqual(changed, b["sddr_overflow_draw_indices"])
                expected = sum(max(0,n-b["sddr_effective_task_cap"]) for n in a["replay_task_counts"].values())
                self.assertEqual(len(changed),expected)
                if i <= 1:
                    self.assertEqual(a["replay_example_sha256"], b["replay_example_sha256"])
            self.assertGreater(max(original[-1]["replay_task_counts"].values()),3)

    def test_nonbinding_cap_does_not_change_draws(self):
        for old,new in zip(simulate(789,None), simulate(789,11)):
            self.assertNotIn("sddr_task_cap", old)
            self.assertEqual(old, {k:v for k,v in new.items() if k in old})
