"""Tests for controlled replay and reference distributions (no real inputs)."""
import math
import random
import unittest

from core.data import Example, Segment
from methods.pgdr import forgetting_from_accuracies
from methods.rrd import ControlledReplay, choose_rollouts, stability
from methods.v4_replay import V4Replay, sddr_probabilities
from scripts.run_v4 import config


class ReplayTests(unittest.TestCase):
    def test_binary_neighborhood_against_full_recalculation(self):
        old = {0: .6, 1: .4, 2: .8}
        counts = [0, 5, 3, 2]
        for tau in (.1, .2):
            def probabilities(hits):
                rows, _, _ = forgetting_from_accuracies(list(enumerate(k/5 for k in hits)), old)
                drops = {i: row['forgetting'] for i, row in enumerate(rows)}
                return rows, sddr_probabilities(range(4), drops, {0, 2}, tau=tau, epsilon=.25)
            rows, p = probabilities(counts)
            alternatives = [p]
            for i in range(4):
                for step in (-1, 1):
                    other = counts.copy()
                    other[i] += step
                    if 0 <= other[i] <= 5:
                        alternatives.append(probabilities(other)[1])
            values = stability(rows, dict.fromkeys(range(4), 5), {0, 2}, tau=tau, epsilon=.25)
            for i, v in values.items():
                self.assertEqual(v['p'], p[i])
                self.assertEqual(v['r'], min(x[i] for x in alternatives))
                self.assertTrue(0 <= v['r'] <= v['p'] <= 1)
                self.assertTrue(0 <= v['g'] <= 1)
                self.assertAlmostEqual(v['g'] * v['p'], v['r'])
            self.assertEqual(values[3]['degradation'], 0.)
            with self.assertRaises(ValueError):
                stability(rows, dict.fromkeys(range(4), 5), {4}, tau=tau, epsilon=.25)

    def test_equal_ce_plans_and_sources_on_identical_history(self):
        plans = []
        for code in ("legacy", "C", "D", "S", "M", "M+"):
            cfg = config("sddr_ce" if code == "C" else "sddr_replay", "instrdialogpp", 42,
                         "unused", group="shuffled")
            if code == "M+":
                cfg["replay"].update(sddr_tau=.2, sddr_task_cap=3)
            if code == "legacy":
                m = V4Replay(cfg)
            else:
                cfg.update(controlled_v6=True, v6_method=code)
                m = ControlledReplay(cfg)
            plan = []
            for sid in range(9):
                batch = [Example(f"task {sid}", str(i), "yes") for i in range(50)]
                seg = Segment(sid, str(sid), batch, [], original_segment_id=17-sid)
                mixed = m._training_examples(segment=seg, model=None, lora=None)
                log = m._last_replay_log
                plan.append([(x.instruction, x.input) for x in mixed])
                self.assertEqual(len(mixed), 56 if sid else 45)
                if code != "legacy":
                    self.assertEqual(set(log["v6_monitor"]), {str(17-i) for i in range(sid)})
                    self.assertTrue(all(x['stage'] < sid for x in log["v6_slots"]))
                    if code == "M+" and sid:
                        self.assertLessEqual(max(log['replay_task_counts'].values()), max(3, math.ceil(11/sid)))
                m._memories.append(m._current_memory)
                rows, _, _ = forgetting_from_accuracies([(j, 0.) for j in range(sid+1)], {0: 1.})
                m._v6_monitor_rows = rows
                m._forgetting_by_segment = {j: row["forgetting"] for j, row in enumerate(rows)}
            plans.append(plan)
        for p in plans[1:-1]:
            self.assertEqual(p, plans[0])
        self.assertNotEqual(plans[-1], plans[0])

    def test_one_coin_per_source(self):
        ctx = dict(seed=789, stage=20, sources=["3","3","4","4",None], gates={"3": 0., "4": 1.})
        state = random.getstate()
        def select(method):
            return choose_rollouts(dict(ctx, method=method), [True, True, False, True, False])
        s, a = select("S")
        m, b = select("M")
        self.assertEqual([x['representative'] for x in a], [x['representative'] for x in b])
        self.assertEqual(sum(s), 2)
        self.assertEqual(len(b), 2)
        self.assertEqual(m, [False, False, False, True, False])
        self.assertEqual((m, b), select("M+"))
        self.assertEqual(random.getstate(), state)
