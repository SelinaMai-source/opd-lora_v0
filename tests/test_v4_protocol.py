import json
import tempfile
import unittest
from pathlib import Path

from core.v32_artifacts import save_stage_predictions
from core.v4_protocol import summarize, targets
from scripts.run_v4 import (ADAPTATIONS, CONTROLS, FIELDS, PHASE0, SEEDS, STREAMS,
                            compare, config, validate_v4)


class ProtocolTests(unittest.TestCase):
    def test_triangular_replacement(self):
        for n in (1, 19, 38):
            selected = [targets(list(range(t+1)), n) for t in range(n)]
            self.assertEqual(sum(map(len, selected)), 2*n-1)
            self.assertEqual(selected[-1], list(range(n)))
            self.assertEqual(selected[:-1], [[i] for i in range(n-1)])

    def test_sparse_metrics_do_not_fabricate_peaks(self):
        row = {"extra": {"per_segment_accuracy": [{"segment_id": 1, "accuracy": .6}]}}
        diagonal = {0: .8, 1: .6}
        summarize(row, diagonal, final=False)
        self.assertIsNone(row["seen_avg_score"])
        self.assertIsNone(row["bwt"])
        self.assertAlmostEqual(row["learning_accuracy"], .7)
        row["extra"]["per_segment_accuracy"].insert(0, {"segment_id":0, "accuracy":.5})
        summarize(row, diagonal, final=True)
        self.assertIsNone(row["forgetting"])
        self.assertAlmostEqual(row["diagonal_drop"], .3)
        self.assertAlmostEqual(row["bwt"], -.3)
        self.assertEqual(row["historical_accuracy"], .5)
        with self.assertRaises(ValueError):
            summarize(row, diagonal, final=False)

    def test_per_task_counts(self):
        with tempfile.TemporaryDirectory() as folder:
            examples = [{"source_segment_id": i, "strict_match":True, "task_aware_match":False}
                        for i,n in enumerate([42,50]) for _ in range(n)]
            counts = save_stage_predictions(folder, 1, examples, expected_counts={0:42, 1:50})
            self.assertEqual(counts[0]["strict_correct"],42)
            with self.assertRaises(ValueError):
                save_stage_predictions(folder, 1, examples[1:], expected_counts={0:42, 1:50})
            with self.assertRaises(ValueError):
                save_stage_predictions(folder, 1, examples)

    def test_pairing_and_registration(self):
        ids = set()
        for name in tuple(PHASE0) + ADAPTATIONS + CONTROLS:
            for seed in SEEDS:
                for stream in STREAMS:
                    cfg = config(name, stream, seed, "dataset.json")
                    self.assertEqual(cfg["replay"]["holdout_seed"], 456)
                    self.assertEqual(cfg["v31"]["target_rho"], .2)
                    self.assertEqual(cfg["seed"], cfg["v31"]["seed"])
                    self.assertEqual(cfg["lora"]["r"], 16)
                    self.assertEqual(cfg["eval"]["schedule"], "diagonal_final")
                    self.assertEqual(cfg["v31"]["stage"], 1 if name in PHASE0 else 2)
                    if name in {"treelora", "saber"}:
                        self.assertEqual(cfg["v31"]["comparison_group"], "oracle_task_id")
                    self.assertEqual(cfg["eval"]["eval_batch_size"], 1 if name == "gainlora" else 8)
                    ids.add(cfg["v31"]["run_id"])
        self.assertEqual(len(ids), 150)
        self.assertEqual(len(PHASE0)*len(SEEDS)*len(STREAMS), 36)
        self.assertEqual(config("sddr_replay",STREAMS[0],456,"x")["opsd"]["gate_scope"],"compat_replay")

    def test_no_cross_stream_cherry_picking(self):
        results = {(name, stream, seed): .4 for name in PHASE0 for stream in STREAMS for seed in SEEDS}
        for seed in SEEDS:
            results["sddr_replay",STREAMS[0],seed] = .5
            results["sddr_current_replay",STREAMS[1],seed] = .5
        report = compare(results)
        for name in ("sddr_replay","sddr_current_replay"):
            self.assertFalse(report[name]["beats_both_on_both_streams"])
        results.pop(("u_ce",STREAMS[1],42))
        self.assertIsNone(compare(results)["sddr_replay"]["beats_both_on_both_streams"])

    def test_validate_rejects_bad_budget(self):
        entry = dict(run_id="example", counts=[42, 50])
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            run = base/"runs"/"example"
            run.mkdir(parents=True)
            final = {"eval."+name: .5 for name in FIELDS}
            final["eval.forgetting"] = None
            (run/"final_metrics.json").write_text(json.dumps({"final":final}))
            for i in range(2):
                stage = run / f"segment_{i:03d}"
                stage.mkdir()
                counts = {k: {"n": n} for k,n in enumerate(entry["counts"][:i+1])}
                (stage/"eval_metrics.json").write_text(json.dumps({"extra": {"task_counts":counts}}))
                train = stage/"train_metrics.json"
                train.write_text(json.dumps({"batches":28 if i else 23, "presentations":56 if i else 45}))
            self.assertEqual(validate_v4(entry, base), run)
            train.write_text(json.dumps({"batches":2, "presentations":55}))
            with self.assertRaises(ValueError):
                validate_v4(entry, base)
