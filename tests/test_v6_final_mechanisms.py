"""CPU-only proofs against explicit binary-flip enumeration and replay logs."""
from collections import Counter
from itertools import combinations
import math
import unittest

from methods.pgdr import forgetting_from_accuracies
from methods.v4_replay import sddr_probabilities
from scripts.v6_final import mechanisms as m


class MechanismsTest(unittest.TestCase):
    def test_full_flip_enumeration_and_first_peak(self):
        data = [[1, 0, 1, 0, 1], [1, 1, 1, 1, 1], [0]*5, [1, 0, 0, 0, 0]]
        best = {0: .8, 1: 1., 2: .4}
        for tau in (.1, .2):
            for compat in (set(), {0, 2}, {1, 3}):
                def policy(arr):
                    rows, _, _ = forgetting_from_accuracies(
                        [(i, sum(xs)/5) for i, xs in enumerate(arr)], best)
                    drops = {i: r["forgetting"] for i, r in enumerate(rows)}
                    return rows, sddr_probabilities(range(len(rows)), drops, compat,
                                                    tau=tau, epsilon=.25)

                def ranking(p):
                    return [0 if abs(a-b) <= 1e-12 else (1 if a > b else -1)
                            for a, b in combinations(p, 2)]

                prev, p = policy(data)
                observed, rank_changes, a, bound = m._flips(prev, compat, tau)
                self.assertEqual(a, .75 if compat else 1.)
                self.assertEqual(bound, a*math.tanh(1/(20*tau)))
                expected, changed = [], 0
                for j in range(len(data)):
                    for k in range(5):
                        altered = [list(row) for row in data]
                        altered[j][k] ^= 1
                        _, q = policy(altered)
                        expected.append(math.fsum(abs(x-y) for x, y in zip(p, q))/2)
                        changed += ranking(p) != ranking(q)
                self.assertEqual(rank_changes, changed)
                self.assertEqual(sorted(observed), sorted(expected))
                self.assertEqual(observed[-5:], [0.]*5)
                self.assertLessEqual(max(observed), bound+1e-12)
        self.assertEqual(m._flips(prev, {0, 1}, .2, uniform=True), ([0.]*20, 0, 0., 0.))

    def test_weak_order_and_nearest_rank(self):
        self.assertEqual(m._weak_rank([.2, .2, .6]), m._weak_rank([.2, .2+1e-16, .6]))
        self.assertNotEqual(m._weak_rank([.2, .2, .6]), m._weak_rank([.2, .21, .59]))
        summary = m._tv([.2]*19+[.5], 7, 1)
        self.assertEqual(summary["tv_p95"], .2)
        self.assertEqual(summary["rank_change_rate"], .35)
        self.assertEqual(summary["violations"], 1)

    def test_historical_cap_and_uniform_provenance(self):
        rows, _, _ = forgetting_from_accuracies([(i, 0.) for i in range(5)], {0: 1.})
        prev = dict(holdout_forgetting_by_segment=rows,
                    v6_probes={str(i): dict.fromkeys(range(5), 0) for i in range(5)})
        initial, planned, extra = m._draws(456, 5, [1., 0., 0., 0., 0.], {0}, .2, True, 3, False)
        log = dict(sddr_tau=.2, sddr_epsilon=.25, sddr_task_cap=3, sddr_effective_task_cap=3,
                   compatible_task_ids=[0], sddr_degradation={str(i): r["forgetting"] for i, r in enumerate(rows)},
                   sddr_initial_probabilities=dict.fromkeys(map(str, range(5)), .2),
                   sddr_overflow_draw_indices=extra, initial_draw_stages=initial,
                   redistributed_slots=len(extra), cap_triggered=bool(extra),
                   v6_slots=[dict(stage=i) for i in planned], replay_task_counts=dict(Counter(planned)))
        tag = dict(origin="v6-final", method="U3", seed=456)
        c, t, values = m._stage(tag, 5, log, prev)
        self.assertAlmostEqual(c["prob_neff"], 5.)
        self.assertAlmostEqual(c["slot_hhi"], sum((v/11)**2 for v in Counter(planned).values()))
        self.assertEqual(t["tv_bound"], 0.)
        self.assertEqual(values, [0.]*25)
        self.assertEqual(len(extra), sum(max(0, n-3) for n in Counter(initial).values()))
        log["redistributed_slots"] += 1
        with self.assertRaisesRegex(ValueError, "pre-cap log"):
            m._stage(tag, 5, log, prev)

    def test_run_units_and_constant_exposure(self):
        self.assertEqual(m._rank([3, 3, 4, 1]), [2.5, 2.5, 4, 1])
        rows = [dict(task_index=i, n_eval=50, final_strict_correct=40,
                     diagonal_strict_correct=50 if i<4 else 40) for i in range(38)]
        scores = m._outcomes(rows)
        self.assertAlmostEqual(scores["BWT"], -.8/37)
        self.assertAlmostEqual(scores["Acc"], .8)
        self.assertEqual(scores["Tail4_pp"], 20.)
        data = [dict(origin=origin, backbone="llama", order="B", Acc=i, BWT=i, Tail4_pp=-i,
                     slot_hhi=i, prob_hhi=1., slot_neff=-i, prob_neff=1.)
                for i in range(3) for origin in ("v6", "v7")]
        for result in m._correlations(data):
            self.assertEqual(result["n_runs"], 3)
            if result["exposure"].startswith("prob_"):
                self.assertIsNone(result["spearman"])
                self.assertIsNone(result["pearson"])
            else:
                self.assertAlmostEqual(abs(result["spearman"]), 1.)
