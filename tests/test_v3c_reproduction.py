import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.export_v3c_reproduction import write_matrix
from scripts.export_v31_results import METRICS, contrasts
from scripts.run_v3c_reproduction import registered, original_recovery


class ReproductionTests(unittest.TestCase):
    def test_registered_experiments(self):
        rows = registered()
        self.assertEqual(len({row["original_run_id"] for row in rows}), 36)
        self.assertEqual(len({row["reproduction_run_id"] for row in rows}), 36)
        self.assertTrue(all(row["letter"] in "RP" for row in rows[:24]))
        self.assertTrue(all(row["letter"] == "U" for row in rows[24:]))
        self.assertEqual({row["seed"] for row in rows}, {456, 789, 42})
        self.assertTrue(all(row["reproduction_run_id"] != row["original_run_id"] for row in rows))

    def test_empty_run_is_not_complete(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            name = registered()[0]["original_run_id"]
            run = path / name
            run.mkdir()
            (run / "final_metrics.json").write_text('{"run_id":"' + name + '"}')
            row = original_recovery([path])[0]
            self.assertEqual(row["recovery_status"], "requires_full_retraining")
            self.assertTrue(row["has_final_metrics"])

    def test_unseen_tasks_are_blank(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "strict.csv"
            write_matrix(path, {0: {0: 0.0}, 1: {0: 0.2, 1: 0.8}})
            with path.open() as handle:
                rows = list(csv.reader(handle))
        self.assertEqual(rows, [["stage", "task_1", "task_2"], ["1", "0.0", ""], ["2", "0.2", "0.8"]])

    def test_pairing_rejects_protocol_mix(self):
        values = {metric: 0.5 for metric in METRICS}
        base = dict(stream="instrdialog", seed=456, metrics_status="complete", **values)
        rows, _ = contrasts([
            dict(base, method_id="v3c_R_ce", training_protocol_id="original"),
            dict(base, method_id="v3c_P_ce", training_protocol_id="reference"),
        ])
        pair = next(r for r in rows if r["contrast"] == "pgdr_minus_random_ce"
                    and r["stream"] == "instrdialog" and r["seed"] == 456)
        self.assertEqual(pair["status"], "incomplete")
        self.assertIsNone(pair["bwt"])
