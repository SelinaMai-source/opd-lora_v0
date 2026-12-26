"""Data-free checks for controlled_v6 validation and export."""
import unittest

from scripts.v6_final import metrics as m


class MetricsTests(unittest.TestCase):
    def test_replay_only_is_per_example_and_short(self):
        log = dict(presentations=4, v6_slots=[{"source":"a", "position":j} for j in range(1,4)],
                   v6_monitor={"a":{"compatible":True}}, opsd_eligible=[False,True,True,True])
        t = dict(v6_lengths=[1,3,1023,1024], v6_eligible=[False,True,True,False],
                 v6_selected=[False,True,True,False], v6_effective=[False,True,False,False],
                 v6_rollout_tokens=[0,2,64,0], v6_decisions=[], lambda_opsd=.2, teacher_calls=1,
                 rollout_sampled_examples=2, rollout_completion_tokens=66, opsd_effective_examples=1)
        m._supervision("D+", log, t)
        with self.assertRaises(ValueError):
            m._supervision("D+", log, dict(t, v6_selected=[False,True,False,False]))

    def test_hidden_teacher_rejected(self):
        log = dict(presentations=1, v6_slots=[], opsd_eligible=[False])
        t = dict(v6_lengths=[1], v6_eligible=[False], v6_selected=[False], v6_effective=[False],
                 v6_rollout_tokens=[0], v6_decisions=[], lambda_opsd=0., teacher_calls=0,
                 rollout_sampled_examples=0, rollout_completion_tokens=0, opsd_effective_examples=0,
                 opsd_skipped_lambda=True, opsd_effective_tokens=0)
        for method in m.CE:
            m._supervision(method, log, t)
            with self.assertRaises(ValueError):
                m._supervision(method, log, dict(t, teacher_calls=1))

    def test_redistribution(self):
        draws = [0,1,0,1,0,1,0,1,0,0,0]
        slots = [dict(stage=k, sha256=str(i), position=i) for i,k in enumerate(draws[:-1]+[1])]
        mem = [{str(i) for i in range(11)}]*2
        log = dict(v6_slots=slots, initial_draw_stages=draws, replay_insertion_positions=list(range(11)),
                   replay_example_sha256=[s["sha256"] for s in slots], replay_task_counts={"0":6,"1":5},
                   sddr_task_cap=3, sddr_effective_task_cap=6, sddr_cap_relaxed=True,
                   sddr_overflow_draw_indices=[10], redistributed_slots=1, cap_triggered=True)
        m._allocation("U3", log, mem)
        with self.assertRaises(ValueError):
            m._allocation("C+", dict(log, sddr_overflow_draw_indices=[9]), mem)
        with self.assertRaises(ValueError):
            m._allocation("D+", dict(log, cap_triggered=False), mem)

    def test_probe_identity_and_causal_probabilities(self):
        snapshots = [{"segment_id":0, "accuracy":.6, "best_historical_accuracy":.6, "forgetting":0.}]
        audit = dict(v6_probes={"0":{str(i):int(i<3) for i in range(5)}},
                     holdout_forgetting_by_segment=snapshots)
        ids, peaks = {}, {}
        m._probes(audit, ids, peaks, [set()], 0)
        audit["v6_probes"]["0"]["other"] = audit["v6_probes"]["0"].pop("0")
        with self.assertRaises(ValueError):
            m._probes(audit, ids, peaks, [set()], 0)
        monitor = dict(accuracy=.6, peak=.6, degradation=0., stage=0, compatible=False, m=5, first=True, p=1.)
        log = dict(v6_monitor={"4":monitor}, sddr_initial_probabilities={"0":1.}, sampler="uniform",
                   sddr_tau=.2, sddr_epsilon=.25)
        m._probabilities("U3", log, snapshots, ["4"])
        monitor["accuracy"] = .8
        with self.assertRaises(ValueError):
            m._probabilities("U3", log, snapshots, ["4"])

    def test_positive_drop_uses_counts_and_excludes_last(self):
        rows = [dict(task_index=i, n_eval=50, diagonal_strict_correct=30,
                     final_strict_correct=20 if i < 4 else (0 if i == 37 else 40)) for i in range(38)]
        summary = m._forgetting(rows)
        self.assertEqual(summary["Tail4_pp"], 20.)
        self.assertEqual(summary["PositiveForgetting_pp"], 80/37)
