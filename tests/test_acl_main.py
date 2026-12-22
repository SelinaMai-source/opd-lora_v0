from contextlib import redirect_stderr
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import run_acl_main as runner
from scripts.acl_plan import (BASELINES, CALIBRATION, CORE, EXTRA_SEEDS, FOLLOWUP, GROUPS, OURS,
                              SEEDS, STREAMS, TRANSFER, WEIGHTS, configs, planned_runs)
from scripts.acl_review import recommendation, review_weight
from scripts.v4_review import digest


class MainPlan(unittest.TestCase):
    def test_counts_and_pairs(self):
        groups = {g: list(planned_runs(g)) for g in GROUPS}
        self.assertEqual([len(r) for r in groups.values()], [6, 6, 48, 20, 24, 24, 6])
        self.assertEqual(len({r["run_id"] for rows in groups.values() for r in rows}), 134)
        self.assertEqual(EXTRA_SEEDS, (2024, 2025))
        self.assertEqual(BASELINES, ("sft", "r_opsd", "sdft", "kpig", "forever", "sers", "clora", "slora"))
        self.assertEqual(CORE, ("r_ce", "u_ce", "sddr_ce", "sddr_vanilla", "sddr_replay"))
        self.assertEqual(TRANSFER, ("r_ce", "sddr_ce", "forever", "sddr_replay"))
        for g, rows in groups.items():
            self.assertEqual(sum(r["diagnostics"] for r in rows), 6 if g == "diagnostics" else 0)
            self.assertEqual({r["order_seed"] for r in rows}, {2027 if g == "shuffled" else None})
            self.assertEqual({r["backbone"] for r in rows}, {"qwen" if g == "qwen" else "llama"})
            for r in rows:
                self.assertIn(r["stream"], STREAMS)
                if g == "diagnostics":
                    self.assertEqual(r["seed"], 456)

    def test_all_configurations(self):
        specs = {k: {"path": k + "/citb.json"} for k in STREAMS}
        for g in GROUPS:
            if g not in CALIBRATION:
                with self.assertRaises(ValueError):
                    list(configs(g, specs))
            for weight in WEIGHTS:
                for cfg in configs(g, specs, weight):
                    self.assertEqual(cfg["eval"]["schedule"], "diagonal_final")
                    self.assertEqual(cfg["train"]["lr"], 2e-4)
                    self.assertEqual(cfg["lora"]["target_modules"], ["q_proj", "v_proj"])
                    self.assertEqual(cfg["opsd"]["log_diagnostics"], g == "diagnostics")
                    self.assertEqual(cfg["v31"]["stage"], 2)
                    self.assertEqual(cfg["v31"]["comparison_group"], "shared_backbone")
                    self.assertEqual(cfg["v31"]["gate_profile"], "strict")
                    method = cfg["v31"]["method_id"]
                    if method == OURS:
                        self.assertEqual(cfg["ce_opsd"]["lambda_opsd"], CALIBRATION.get(g, weight))
                        self.assertEqual(cfg["opsd"]["rollout_temperature"], .5)
                        self.assertEqual(cfg["opsd"]["gate_scope"], "compat_replay")
                    else:
                        self.assertEqual(cfg["ce_opsd"]["lambda_opsd"],
                                         .2 if method in ("r_opsd", "sddr_vanilla") else 0.)
                    if g == "qwen":
                        self.assertEqual(cfg["model"]["hf_model_name_or_path"], "${OPD_QWEN_ROOT}")

    def test_review_flags(self):
        for bad in ([], ["--stage", "all"], ["--calibrate"], ["--followup"],
                    ["--followup", "--approve-calibration", "digest"],
                    ["--register-only", "--approve-summary", "digest"],
                    ["--calibrate", "--approve-summary", "digest", "--selected-lambda", ".2"]):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                runner.parse_args(bad)

    def test_release_boundaries(self):
        with TemporaryDirectory() as name, patch.dict(os.environ, {}), \
                patch.object(runner.engine, "git_dirty", return_value=False), \
                patch.object(runner, "register_plan", return_value=({"runs": list(range(134))}, {})), \
                patch.object(runner, "register_group"), patch.object(runner, "report"), \
                patch.object(runner, "run_group") as launch, \
                patch.object(runner, "review_screen", return_value={"stage1_summary": "ok"}), \
                patch.object(runner, "calibration_review") as review:
            base = Path(name)
            evidence = {"recommended_lambda": .5}
            sha = digest(evidence)
            review.return_value = dict(**evidence, review_digest=sha)
            def run(*argv):
                runner.run(runner.parse_args(argv), base, base / "stage1", base)
            run("--register-only")
            launch.assert_not_called()
            with self.assertRaises(FileNotFoundError):
                run("--followup", "--approve-calibration", sha, "--selected-lambda", ".5")
            launch.assert_not_called()
            run("--calibrate", "--approve-summary", "ok")
            self.assertEqual([c.args[1] for c in launch.call_args_list], list(CALIBRATION))
            launch.reset_mock()
            with self.assertRaises(ValueError):
                run("--followup", "--approve-calibration", "wrong", "--selected-lambda", ".5")
            launch.assert_not_called()
            run("--followup", "--approve-calibration", sha, "--selected-lambda", ".5")
            self.assertEqual([c.args[1] for c in launch.call_args_list], list(FOLLOWUP))
            with self.assertRaises(RuntimeError):
                run("--followup", "--approve-calibration", sha, "--selected-lambda", "1")

    def test_common_weight_and_tie_break(self):
        scores = {w: {f"{s}/{i}": .42 for i in SEEDS for s in STREAMS} for w in WEIGHTS}
        self.assertEqual(recommendation(scores)["recommended_lambda"], .2)
        scores[.5]["instrdialog/456"] = .48
        scores[1.]["instrdialogpp/789"] = .48
        rec = recommendation(scores)
        self.assertEqual(rec["recommended_lambda"], .5)
        self.assertAlmostEqual(rec["candidates"]["0.5"]["mean"], .43)
        review = dict(**rec, review_digest=digest(rec))
        self.assertEqual(review_weight(review, .5, digest(rec))["selected_lambda"], .5)
        review["recommended_lambda"] = 1.
        with self.assertRaises(ValueError):
            review_weight(review, 1., digest(rec))
