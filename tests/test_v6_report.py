import csv
import gzip
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.v6 import report


def stage(i, tasks, active=True):
    n = 56 if i else 45
    replay = n - 45
    histories = {str(k): dict(stage=k, p=1/i, r=0.5/i, g=.5, m=5) for k in range(i)}
    slots = [dict(position=j, stage=0, source="0", source_name=tasks[0][0], sha256="a"*64)
             for j in range(replay)]
    log = dict(segment_id=i, segment_name=tasks[i][0], n_current=45, n_replay_actual=replay,
               presentations=n, replay_task_counts={"0": replay} if replay else {},
               sddr_tau=.1, sddr_epsilon=.25, v6_monitor=histories, v6_slots=slots,
               replay_example_sha256=["a"*64]*replay)
    decision = dict(source="0", candidates=list(range(replay)), representative=1,
                    g=.5, u=.25 if active else .75, passed=active)
    flags = [j == 1 and i > 0 and active for j in range(n)]
    train = dict(replay_log=log, supervised_examples=n, n_replay=replay, skipped_unsupervised=0,
                 holdout_in_train=False, holdout_in_memory=False, eval_split_read_for_selection=False,
                 holdout_n=5, holdout_seed=456, lambda_opsd=.2, v6_eligible=[j < replay for j in range(n)],
                 v6_selected=flags, v6_effective=flags.copy(), v6_rollout_tokens=[3*e for e in flags],
                 rollout_sampled_examples=sum(flags), opsd_effective_examples=sum(flags),
                 rollout_completion_tokens=3*sum(flags), teacher_calls=sum(flags),
                 v6_decisions=[decision] if i else [], monitor_seconds=2., training_seconds=3.,
                 training_exclusive_seconds=1., training_peak_gpu_bytes=128, monitor_peak_gpu_bytes=64)
    train["train.n_steps"] = (n+1)//2
    ev = dict(evaluation_seconds=4., peak_gpu_bytes=256, evaluation_peak_gpu_bytes=256,
              current_acc=1., coverage="final" if i == 37 else "diagonal", evaluated_tasks=38 if i == 37 else 1)
    return train, ev


def fixture(root):
    folder = root / "runs" / "v6_M_456"
    tasks = report.signature()
    (folder / "adapter").mkdir(parents=True)
    (folder / "adapter/adapter_model.safetensors").write_bytes(b"test")
    (folder / "v6_complete.json").write_text(json.dumps(dict(
        wall_seconds=300, git_sha="a"*40, adapter_sha256=hashlib.sha256(b"test").hexdigest())))
    (folder / "eval_debug").mkdir()
    for i in range(38):
        path = folder / f"segment_{i:03d}"
        path.mkdir()
        t, e = stage(i, tasks, active=i % 2 == 1)
        (path / "train_metrics.json").write_text(json.dumps(t))
        rows = [dict(source_segment_id=k, source_segment_name=tasks[k][0], source_example_idx=j,
                     strict_match=True, raw_generated_output=" ", token_f1=.5, rouge_l=.25)
                for k in (range(38) if i == 37 else [i]) for j in range(tasks[k][1])]
        with gzip.open(folder / f"eval_debug/eval_segment_{i:03d}.json.gz", "wt") as fh:
            json.dump(dict(segment_id=i, examples=rows), fh)
        if i == 37:
            e.update(seen_avg_score=1., historical_accuracy=1., learning_accuracy=1., bwt=0.,
                     token_f1_mean=.5, rouge_l_mean=.25)
            (folder / "final_metrics.json").write_text(json.dumps(dict(
                run_id=folder.name, final=dict(segment_id=37, **{"eval."+k: v for k, v in e.items()}))))
        (path / "eval_metrics.json").write_text(json.dumps(e))
    return folder


class ReportTests(unittest.TestCase):
    def test_partial_validation_and_incomplete_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root / "report"
            folder = fixture(root)
            with self.assertRaises(ValueError):
                report.generate(root, dest, require_complete=True)
            self.assertFalse(dest.exists())
            result = report.generate(root, dest)
            self.assertEqual(result["status"], "incomplete")
            self.assertFalse(result["signals"])
            self.assertEqual(len(list(dest.iterdir())), 7)
            self.assertEqual(result["methods"]["M"]["rollouts"]["mean"], 19)
            self.assertEqual(result["methods"]["M"]["gate_pass_rate"], 19/37)
            self.assertEqual(len((dest / "tasks.csv").read_text().splitlines()), 39)
            self.assertEqual(len((dest / "paired_differences.csv").read_text().splitlines()), 1)
            old = (dest / "decision_summary.json").read_bytes()
            (folder / "segment_003/train_metrics.json").write_text('{"train.loss":NaN}')
            with self.assertRaisesRegex(ValueError, "non-finite"):
                report.generate(root, dest)
            self.assertEqual((dest / "decision_summary.json").read_bytes(), old)

    def test_decision_and_budget_audits(self):
        order = report.signature()
        tag = {"run_id": "v6_M_456", "method": "M", "seed": 456}
        for field in ("train.n_steps", "n_replay", "teacher_calls"):
            t, ev = stage(2, order)
            t[field] += 1
            with self.assertRaises(ValueError):
                report._stage(tag, order, 2, t, ev)
        t, ev = stage(2, order)
        t["v6_decisions"][0]["u"] = .5
        with self.assertRaisesRegex(ValueError, "stability"):
            report._stage(tag, order, 2, t, ev)
        t, ev = stage(4, order)
        tag["method"] = "M+"
        t["replay_log"]["sddr_tau"] = .2
        with self.assertRaisesRegex(ValueError, "Cap3"):
            report._stage(tag, order, 4, t, ev)

    def test_complete_paired_export(self):
        def collect(folder, code, seed, tasks):
            r = dict.fromkeys((*report.SCORES, *report.COSTS, "empty_rate", "gate_passed", "gate_trials",
                               "mean_top_share", "mean_sources", "mean_effective_sources"), 0)
            r.update(method="M+" if code == "Mplus" else code, seed=seed, Acc=.4,
                     rollouts={"C": 0, "D": 200, "S": 100, "M": 80, "Mplus": 90}[code])
            if code == "M":
                r["Acc"] += .00003 if seed == 456 else -.00001
            return r, [r], [r], [r]

        with tempfile.TemporaryDirectory() as tmp, patch.object(report, "_collect", side_effect=collect):
            root = Path(tmp)
            for seed in report.SEEDS:
                for code in report.CODES:
                    p = root / "runs" / f"v6_{code}_{seed}"
                    p.mkdir(parents=True)
                    (p / "v6_complete.json").touch()
            result = report.generate(root, root / "out", True)
            self.assertEqual(result["status"], "manual_review")
            self.assertFalse(result["auto_continue"])
            self.assertTrue(result["signals"]["M"]["at_least_ce"])
            self.assertEqual(result["paired"]["M-C"]["wins"], 1)
            self.assertAlmostEqual(result["paired"]["M-D"]["rollout_saving"]["mean"], .6)
            self.assertNotIn("rollout_saving", result["paired"]["M-C"])
            with (root / "out/paired_differences.csv").open() as fh:
                pairs = list(csv.DictReader(fh))
            self.assertEqual(len(pairs), 21)
            self.assertAlmostEqual(float(pairs[0]["Acc_pp"]), .003)
