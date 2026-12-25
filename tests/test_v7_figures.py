"""The plotter consumes public scalar summaries only, even in headless tests."""
from pathlib import Path
import unittest
from unittest.mock import patch
from xml.etree import ElementTree

from scripts.v7 import figures as f


def _tables(methods):
    tables = {name: [] for name in ("runs", "paired_differences", "exchange_diagnostics",
                                     "recovery", "replay_diagnostics")}
    for seed in f.SEEDS:
        for method in (*methods, "v6 M+"):
            tag = dict(seed=str(seed), method=method, run_id=f.report.run_id(method, seed))
            if method != "Joint":
                tables["paired_differences"].append(dict(tag, pair="Joint-"+method, Acc_pp="0",
                                                         Tail4_improvement_pp="0"))
            if method == "v6 M+":
                continue
            tables["runs"].append(dict(tag, train_sec="1500", Acc=".4", rollouts="0", effective_js="0",
                                       gold_prefix_js="0", PositiveForgetting_pp="0", Tail4_pp="0",
                                       exchange_count="0"))
            for i in range(38):
                row = dict(tag, task_index=str(i), history=str(i), initial_sources=str(min(i, 10)),
                           positive="0", positive_outside="0", exchanged="0", opportunity="0")
                tables["exchange_diagnostics"].append(row)
                tables["replay_diagnostics"].append(dict(row, exchanged="False", opportunity="False"))
    return tables


class FigureTests(unittest.TestCase):
    def test_empty_interventions_zero_variance_and_optional_arm(self):
        for methods in (f.report.CORE, f.report.METHODS):
            inputs = _tables(methods)
            with patch.object(f.report, "_rows", side_effect=lambda p: inputs[p.stem]):
                svgs = f._render(Path("."), methods)
                self.assertEqual(svgs, f._render(Path("."), methods))
                self.assertEqual(len(svgs), 5)
                for name, svg in svgs.items():
                    root = ElementTree.fromstring(svg)
                    self.assertTrue(root.tag.endswith("}svg"))
                    self.assertNotIn("<image", svg)
                    if name != "mechanisms":
                        self.assertEqual("Random-Swap" in svg, "Random-Swap" in methods)
                self.assertIn("0 / 0", svgs["coverage_exchange"])

    def test_mismatched_intervention_or_missing_pair(self):
        tables = _tables(f.report.CORE)
        with patch.object(f.report, "_rows", side_effect=lambda p: tables[p.stem]):
            tables["exchange_diagnostics"][-1]["exchanged"] = "1"
            with self.assertRaisesRegex(ValueError, "inconsistent"):
                f._render(Path("."), f.report.CORE)
            tables["paired_differences"].pop()
            with self.assertRaisesRegex(ValueError, "seed pairing"):
                f._render(Path("."), f.report.CORE)
