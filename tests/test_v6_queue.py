"""Dry-run the fixed matrix and human stop without launching a subprocess."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.artifacts import atomic_json
from scripts.reproduce import load
from scripts.v6 import run
from scripts.v6.protocol import registration


class ScheduleTests(unittest.TestCase):
    def test_skip_completed_then_stop(self):
        items = registration()
        expected = [f"v6_{code}_{seed}" for seed in [456, 42, 789]
                    for code in ["C", "D", "S", "M", "Mplus"]]
        self.assertEqual([r["run_id"] for r, _, _ in items], expected)
        calls, reports = [], []
        sha = "0"*40

        def record(item, assets, out, revision, lock, done):
            row = item[0]
            calls.append(row["run_id"])
            directory = out/"runs"/row["run_id"]
            directory.mkdir()
            atomic_json(directory/"v6_complete.json", dict(git_sha=sha, config_sha256=row["config_sha256"]))
            return True

        with (tempfile.TemporaryDirectory() as temp, patch.object(run, "clean_revision", return_value=sha),
              patch.object(run, "registration", return_value=items), patch.object(run, "train", record),
              patch.object(run, "check_inputs"), patch("scripts.v6.report._collect"),
              patch.object(run, "generate", side_effect=lambda *args, **kw: reports.append(len(calls)))):
            folder = Path(temp)
            run.execute(folder, folder, None)
            self.assertEqual(calls, expected)
            self.assertEqual(reports, [5, 10, 15])
            run.execute(folder, folder, None)
            self.assertEqual(calls, expected)
            status = load(folder/"status.json")
            self.assertEqual(status["state"], "manual_review")
            self.assertFalse(status["auto_continue"])
