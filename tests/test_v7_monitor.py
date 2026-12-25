"""Probe identity, score lag, and unchanged task-level SDDR monitoring."""
import copy
import unittest
from unittest.mock import patch

from core.data import Example
from methods.pgdr import score_holdout_map
from methods.v7_monitor import advance, contributions, observations, priorities


def probes(values):
    return {f"id{i}": v for i, v in enumerate(values)}


class ProbeTests(unittest.TestCase):
    def test_same_missed_probe_and_alternating_misses(self):
        for values, expected in [([0, 1, 1, 1, 1], .2), ([1, 0, 1, 1, 1], 0.)]:
            state = {}
            self.assertEqual(priorities(state), {})
            baseline = probes([1.] * 5)
            advance(state, {0: baseline})
            self.assertEqual(priorities(state), {0: 0.})
            advance(state, {0: probes([0, 1, 1, 1, 1]), 1: baseline})
            self.assertEqual(priorities(state)[0], 0.)
            self.assertEqual(contributions(state, instant=True)[0]["id0"], 1.)
            advance(state, {0: dict(reversed(probes(values).items())), 1: baseline, 2: baseline})
            self.assertEqual(priorities(state), {0: expected, 1: 0., 2: 0.})

    def test_initial_score_not_peak_and_atomic_rejection(self):
        state = {}
        for i, x in enumerate((.5, 1., .3, .2)):
            advance(state, {j: probes([x]*5) for j in range(i+1)})
        self.assertAlmostEqual(priorities(state)[0], .2)
        before = copy.deepcopy(state)
        for change in ({}, {"unknown": 1.}, probes([float("nan")]*5)):
            with self.assertRaises(ValueError):
                advance(state, {i: change if i == 3 else probes([.5]*5) for i in range(5)})
            self.assertEqual(state, before)

    def test_single_pass_anonymous_identity_and_shape(self):
        examples = [Example("instruction", f"prompt-{i}", "yes") for i in range(5)]
        def scores(sid):
            return [dict(instruction=ex.instruction, input_text=ex.input, source_segment_id=sid,
                         strict_match=i == 1, token_f1=i/4) for i, ex in enumerate(examples)]
        def evaluate(**kwargs):
            return .2, .3, {}, list(reversed(scores(kwargs["segment_id"])))
        measured = {}
        with patch("core.evaluate._eval_segment", side_effect=evaluate) as fn:
            raw = score_holdout_map(None, {0: examples, 1: examples}, probe_scores=measured,
                                    source_shapes={0: "short", 1: "generation"})
        self.assertEqual(fn.call_count, 2)
        self.assertEqual(raw, [(0, .2), (1, .2)])
        self.assertEqual(sorted(measured[0].values()), [0, 0, 0, 0, 1])
        self.assertEqual(sorted(measured[1].values()), [0, .25, .5, .75, 1])
        self.assertTrue(set(measured[0]).isdisjoint(measured[1]))
        self.assertTrue(all(len(x) == 64 for x in measured[0]))
        self.assertEqual(observations(0, examples[::-1], scores(0), "short"), measured[0])
        for bad in (scores(1), scores(0)[:-1], scores(0) + [scores(0)[0]]):
            with self.assertRaises(ValueError):
                observations(0, examples, bad, "short")
