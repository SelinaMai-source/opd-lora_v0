"""Contract tests for the compact configuration catalog and archived tables."""
from copy import deepcopy
import unittest

from scripts import report
from scripts.acl_review import recommendation
from scripts.reproduce import ROOT, catalog, load


class ReleaseTests(unittest.TestCase):
    def test_cap_only_changes_allocation_and_identifiers(self):
        matrix = catalog()
        self.assertEqual(len(matrix), 173)
        caps = [rid for rid, (_, meta) in matrix.items() if meta["group"] == "cap3"]
        self.assertEqual(len(caps), 3)
        for rid in caps:
            control = rid.replace("_cap3_", "_shuffled_")
            cfg = deepcopy(matrix[rid][0])
            self.assertEqual(cfg["replay"].pop("sddr_task_cap"), 3)
            cfg["output"]["run_name"] = control
            cfg["v31"].update(run_id=control, experiment_group="shuffled")
            self.assertEqual(cfg, matrix[control][0])
            for k in ("data_sha256", "model_sha256"):
                self.assertEqual(matrix[rid][1][k], matrix[control][1][k])

    def test_rebuild_including_diagnostics(self):
        base = ROOT / "results/v4/acl_main"
        data = report.rebuild(load(base / "report.json"))
        self.assertEqual(report.render_report(data), (base / "report.md").read_text())
        self.assertEqual(report.render_frontier(data), (base / "frontier.svg").read_text())
        self.assertEqual(report.render_mechanisms(data), (base / "mechanisms.svg").read_text())

    def test_weight_selection(self):
        saved = load(ROOT / "results/v4/acl_main/calibration/calibration_review.json")
        scores = {float(k): v["by_seed"] for k, v in saved["candidates"].items()}
        self.assertEqual(recommendation(scores)["recommended_lambda"], 0.2)


if __name__ == "__main__":
    unittest.main()
