import unittest
from xml.etree import ElementTree as ET

from scripts.acl_mechanisms import METHODS, STREAMS, render_mechanisms


def fixture():
    rows = {}
    for method in METHODS:
        for stream in STREAMS:
            row = {"cosine": {"n": 300}, "grad_cos_neg_frac": 0.32}
            for kind in ("compatible_replay", "incompatible_replay"):
                skipped = method == "sddr_replay" and kind == "incompatible_replay"
                jsd = {"n": 0} if skipped else {"n": 135, "median": .018, "p10": .002, "p90": .109}
                row[kind] = {"jsd": jsd, "effective": jsd["n"], "presented": 300}
            rows[f"{method}/{stream}/456"] = row
    return {"selected_lambda": .2, "mechanisms": rows}


class FigureTest(unittest.TestCase):
    def test_missing_sources_are_labelled(self):
        report = fixture()
        svg = render_mechanisms(report)
        self.assertEqual(svg, render_mechanisms(report))
        root = ET.fromstring(svg)
        self.assertEqual(len(root.findall(".//*[@data-source]")), 12)
        empty = root.findall(".//*[@data-n='0']")
        self.assertEqual(len(empty), 2)
        for group in empty:
            self.assertIn("Unobserved", "".join(group.itertext()))
            self.assertEqual(group.get("data-source"), "incompatible_replay")
            self.assertIsNone(group.find("{*}path"))

    def test_distinguish_zero_fraction_from_absent_gradient(self):
        report = fixture()
        row = next(iter(report["mechanisms"].values()))
        row.update(cosine={"n": 0}, grad_cos_neg_frac=None)
        self.assertIn("No valid cosines", render_mechanisms(report))
        row.update(cosine={"n": 10}, grad_cos_neg_frac=0.)
        self.assertIn(">0.0%<", render_mechanisms(report))

    def test_reject_incomplete_and_invalid_reports(self):
        report = fixture()
        row = next(iter(report["mechanisms"].values()))
        row["compatible_replay"]["effective"] -= 1
        with self.assertRaises(ValueError):
            render_mechanisms(report)
        report = fixture()
        report["mechanisms"].popitem()
        with self.assertRaises(ValueError):
            render_mechanisms(report)
