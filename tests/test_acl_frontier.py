"""Synthetic in-memory checks. No experiment directories are read or written."""
import math
import unittest
from xml.etree import ElementTree as ET

from scripts.acl_frontier import METHODS, STREAMS, _frontier, render_frontier


def fixture():
    rows = {}
    for stream in STREAMS:
        table = rows[stream] = {}
        for i, name in enumerate(METHODS):
            table[name] = dict(total_training_seconds={"mean": 500 + i * 50},
                               seen_avg_score={"mean": .45 - i * .002},
                               historical_accuracy={"mean": .36 + i * .002})
    return {"tables": {"main": rows}, "selected_lambda": .5}


class FrontierTest(unittest.TestCase):
    def test_frontier_includes_all_and_only_pareto_ties(self):
        points = dict(a=(1, .5), b=(2, .5), c=(2, .6), d=(2, .6), e=(3, .59), f=(4, .61))
        self.assertEqual(_frontier(points), ["a", "c", "d", "f"])

    def test_metrics_independent_and_repeatable(self):
        report = fixture()
        svg = render_frontier(report)
        self.assertEqual(svg, render_frontier(report))
        root = ET.fromstring(svg)
        self.assertEqual(len(root.findall(".//*[@data-method]")), 52)
        for stream in STREAMS:
            for metric, count in [("seen_avg_score", 1), ("historical_accuracy", 13)]:
                panel = root.find(f".//*[@id='{stream}-{metric}']")
                self.assertEqual(len(panel.findall(".//*[@data-frontier='1']")), count)

    def test_tied_points_are_not_jittered_and_labels_are_separate(self):
        report = fixture()
        for rows in report["tables"]["main"].values():
            for row in rows.values():
                row["total_training_seconds"]["mean"] = 502
                row["seen_avg_score"]["mean"] = row["historical_accuracy"]["mean"] = .42
        root = ET.fromstring(render_frontier(report))
        for panel in root.findall("{*}g"):
            centers, labels = set(), []
            for method in panel.findall(".//*[@data-method]"):
                self.assertEqual(method.get("data-frontier"), "1")
                dot = method.find(".//*[@r='5']")
                centers.add((dot.get("cx"), dot.get("cy")))
                badge = method.find(".//*[@r='10.5']")
                center = float(badge.get("cx")), float(badge.get("cy"))
                self.assertTrue(all(math.dist(center, old) > 21 for old in labels))
                labels.append(center)
            self.assertEqual(len(labels), 13)
            self.assertEqual(len(centers), 1)

    def test_reject_incomplete_or_invalid_tables(self):
        report = fixture()
        rows = report["tables"]["main"]["instrdialog"]
        rows["sft"]["total_training_seconds"]["mean"] = float("nan")
        with self.assertRaises(ValueError):
            render_frontier(report)
        del rows["sft"]
        with self.assertRaises(ValueError):
            render_frontier(report)
        with self.assertRaises(ValueError):
            render_frontier(dict(fixture(), selected_lambda=None))
