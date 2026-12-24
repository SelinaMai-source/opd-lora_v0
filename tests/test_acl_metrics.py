"""CPU-only tests of ACL Main reporting, with synthetic metrics inside temporary directories."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import acl_metrics as metrics
from scripts.acl_plan import CORE, DESIGN, OURS, SEEDS, STREAMS


def fake_rows():
    rows = {}
    for group, (methods, seeds) in {**DESIGN, "stage1": ((*CORE, "sddr_current_replay"), SEEDS)}.items():
        for stream in STREAMS:
            for method in methods:
                for s in seeds:
                    score = {"stage1": .1, "calib050": .5, "calib100": .9, "shuffled": .3,
                             "qwen": .4, "extra_seeds": .6, "diagnostics": 1.}.get(group, .2)
                    row = dict.fromkeys(metrics.MAIN + metrics.APPENDIX, score)
                    if method == "sers":
                        row["sers_greedy_label_examples"] = 25
                    rows[group, method, stream, s] = row
    return rows


class ACLReportTests(unittest.TestCase):
    def test_exact_paired_inference(self):
        with self.assertRaises(ValueError):
            metrics.paired([.2] * 4, [.1] * 5)
        p = metrics.paired([.2] * 5, [.1] * 5)
        self.assertEqual(p["wins"], 5)
        self.assertEqual(p["wilcoxon_p_two_sided"], .0625)
        self.assertEqual(p["bootstrap_ci95"], [.1, .1])
        tie = metrics.paired([.1, .1, .3, .3, .2], [.2] * 5)
        self.assertEqual((tie["wins"], tie["ties"], tie["losses"]), (2, 1, 2))
        self.assertEqual(tie["wilcoxon_n"], 4)
        self.assertEqual(tie["wilcoxon_p_two_sided"], 1.)
        self.assertIsNone(metrics.paired([.2] * 5, [.2] * 5)["wilcoxon_p_two_sided"])

    def test_core_pairs_exact_seeds_at_selected_lambda(self):
        rows = fake_rows()
        stream = STREAMS[0]
        with patch.object(metrics, "_collect", return_value=(rows, {})):
            review = metrics.build_report(Path("s1"), Path("main"), None)
            self.assertEqual(review["completed"]["calib050"], 6)
            self.assertEqual(set(review["tables"]), {"stage1"})
            self.assertIn(OURS, review["tables"]["stage1"][stream])
            self.assertEqual(review["measurements"]["calib050"], {})
            for weight, score in ((.2, .1), (.5, .5), (1., .9)):
                report = metrics.build_report(Path("s1"), Path("main"), weight)
                self.assertEqual(sum(report["completed"].values()), 36 + 134)
                self.assertIn("Five-seed pairs", metrics.render_report(report))
                table = report["tables"]
                self.assertAlmostEqual(table["main"][stream][OURS]["seen_avg_score"]["mean"], score)
                self.assertAlmostEqual(table["core"][stream][OURS]["seen_avg_score"]["mean"],
                                       (3 * score + 2 * .6) / 5)
                self.assertAlmostEqual(table["qwen"][stream][OURS]["seen_avg_score"]["mean"], .4)
                self.assertAlmostEqual(table["shuffled"][stream][OURS]["seen_avg_score"]["mean"], .3)
                comparison = report["core_comparisons"][stream]["r_ce"]
                self.assertEqual(comparison["wins"], 3 if weight != .2 else 0)
                self.assertEqual(comparison["seeds"], [456, 789, 42, 2024, 2025])
                self.assertIn("sft", report["pareto"][stream])
            del rows["calib050", OURS, stream, 789]
            report = metrics.build_report(Path("s1"), Path("main"), .5)
            self.assertNotIn(OURS, report["tables"]["main"][stream])
            self.assertNotIn(stream, report["core_comparisons"])
            self.assertNotIn(stream, report["pareto"])
            self.assertIn(STREAMS[1], report["pareto"])
            with self.assertRaises(ValueError):
                metrics.build_report(Path("s1"), Path("main"), .7)

    def test_time_accuracy_dominance(self):
        def point(acc, seconds):
            return {"seen_avg_score": {"mean": acc}, "total_training_seconds": {"mean": seconds},
                    "rollout_sampled_examples": {"mean": 8}}
        data = metrics._pareto(dict(sft=point(.7, 100), faster=point(.6, 80), worse=point(.7, 110),
                                    tied=point(.7, 100), lower=point(.55, 80)))
        self.assertEqual({k for k, v in data.items() if v["frontier"]}, {"sft", "faster", "tied"})
        self.assertEqual(data["faster"]["time_relative_to_sft"], .8)

    def test_load_only_completed_validated_results(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            group = root / "calib050"
            run = group / "sample"
            run.mkdir(parents=True)
            entry = dict(experiment_group="calib050", run_id="sample", method_id=OURS, stream=STREAMS[0],
                         counts=[50, 50], seed=456, backbone="llama", order_seed=None, diagnostics=False)
            (group / "manifest.json").write_text(json.dumps([entry, dict(entry, run_id="incomplete", seed=42)]))
            states = dict(sample=dict(status="completed", result_dir=str(run)), incomplete=dict(status="running"))
            (group / "status.json").write_text(json.dumps(states))
            final = {"eval." + k: .5 for k in metrics.MAIN[:4] + metrics.APPENDIX[:-1]}
            final["eval.forgetting"] = None
            (run / "final_metrics.json").write_text(json.dumps(dict(run_id="sample", final=final)))
            for i in range(2):
                segment = run / f"segment_{i:03d}"
                segment.mkdir()
                training = dict(training_seconds=2.5, rollout_sampled_examples=i, lambda_opsd=.5)
                (segment / "train_metrics.json").write_text(json.dumps(training))
                (segment / "eval_metrics.json").write_text(json.dumps(dict(peak_gpu_bytes=(2 - i) * 2**30)))
            report = metrics.build_report(root / "stage1", root, None)
            self.assertNotIn(str(root), json.dumps(report, allow_nan=False))
            self.assertNotIn("main", report["tables"])
            self.assertEqual(report["completed"]["calib050"], 1)
            self.assertNotIn("calib050", report["tables"])
            self.assertEqual(report["measurements"]["calib050"], {})
            locked = metrics.build_report(root / "stage1", root, .5)
            result = locked["measurements"]["calib050"][f"{OURS}/{STREAMS[0]}/456"]
            self.assertEqual(result["total_training_seconds"], 5.)
            self.assertEqual(result["rollout_sampled_examples"], 1)
            self.assertEqual(result["peak_gpu_gib"], 2.)
            for problem in (dict(training, lambda_opsd=.2), dict(training, rollout_sampled_examples=None)):
                (segment / "train_metrics.json").write_text(json.dumps(problem))
                with self.assertRaises(ValueError):
                    metrics.build_report(root / "stage1", root, None)

    def test_diagnostics_keep_filtered_sources_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / "sample"
            segment = run / "segment_000"
            segment.mkdir(parents=True)
            entry = dict(run_id="sample", method_id=OURS, diagnostics=True, counts=[50])
            final = {"eval." + k: .5 for k in metrics.MAIN[:4] + metrics.APPENDIX[:-1]}
            final["eval.forgetting"] = None
            (run / "final_metrics.json").write_text(json.dumps(dict(run_id="sample", final=final)))
            (segment / "eval_metrics.json").write_text(json.dumps(dict(peak_gpu_bytes=2**30)))
            sources = {name: dict(n_presented=1, n_effective=0, samples=[])
                       for name in ("current", "compatible_replay", "incompatible_replay")}
            scored = dict(jsd=.1, teacher_entropy=1., student_entropy=2.)
            sources["compatible_replay"].update(n_effective=1, samples=[scored])
            probe = dict(cosine=-.5, ce_gnorm=1., opsd_gnorm=1.)
            training = dict(training_seconds=1., rollout_sampled_examples=1, lambda_opsd=.5,
                            opsd_effective_examples=1, opsd_skipped_scope=2, opsd_skipped_quality=0,
                            diagnostics=dict(by_source=sources, gradient_probes=[probe]))
            (segment / "train_metrics.json").write_text(json.dumps(training))
            _, evidence = metrics._read_run(run, entry, .5)
            self.assertEqual(evidence["grad_cos_neg_frac"], 1.)
            self.assertEqual(evidence["compatible_replay"]["jsd"]["mean"], .1)
            self.assertEqual(evidence["incompatible_replay"]["jsd"], {"n": 0})
            report = metrics.build_report(root / "stage1", root, .5)
            report["mechanisms"]["test"] = evidence
            self.assertIn("incompatible_replay | 0/1 | —", metrics.render_report(report))
