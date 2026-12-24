"""Regression tests for the offline audit. No model or checkpoints required."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts import verify_results as audit


class ReleaseAuditTests(unittest.TestCase):
    def test_historical_scores_exclude_last_task(self):
        acc, hist, learn, bwt, drop = audit.macro([0.0, 0.5, 1.0], [1.0, 0.0, 1.0])
        self.assertEqual((acc, hist, learn, bwt, drop), (0.5, 0.25, 2 / 3, -0.25, 0.5))

    def test_mismatches_fail_at_the_named_field(self):
        for score in (0.25, float("nan"), float("inf"), True):
            with self.subTest(score=score), self.assertRaisesRegex(ValueError, "run/acc"):
                audit.compare({"acc": score}, {"acc": 1.0}, "run")
        with self.assertRaisesRegex(ValueError, "wrong keys"):
            audit.compare({"x": 0.2}, {"y": 0.2}, "table")

    def test_exact_signs_and_ties(self):
        p = audit.paired([0.3] * 5, [0.2] * 5)
        self.assertEqual(p["bootstrap_ci95"], [0.1, 0.1])
        self.assertEqual(p["wilcoxon_p_two_sided"], 2 / 32)
        p = audit.paired([0.1, 0.2, 0.2, 0.2, 0.3], [0.2] * 5)
        self.assertEqual((p["wilcoxon_n"], p["wilcoxon_p_two_sided"]), (2, 1))

    def test_release_and_export(self):
        report = json.loads((audit.ROOT / "report.json").read_bytes())
        values, tasks = audit.audit_runs(audit.ROOT, report)
        tables, pairs = audit.build_tables(values)
        audit.compare(report["tables"], tables, "tables")
        audit.compare(report["core_comparisons"], pairs, "core_comparisons")
        audit.audit_cap3(audit.ROOT / "order_b_cap3", tasks)
        with TemporaryDirectory() as folder:
            output = Path(folder)
            audit.write_latex(tables, output)
            for table, rows in (("1", 26), ("2", 10), ("3a", 8), ("3b", 8)):
                tex = (output / f"table{table}.tex").read_text(encoding="utf-8")
                self.assertEqual(tex.count(r"\texttt{"), rows)
                self.assertEqual(tex.count(r"sddr\_replay"), 2)
                self.assertNotIn("Cap3", tex)
                self.assertEqual(tex.count("{"), tex.count("}"))
