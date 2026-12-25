import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.artifacts import atomic_json
from scripts.v7 import run
from scripts.v7.protocol import CORE, OPTIONAL, registration


class Queue(unittest.TestCase):
    def exercise(self, green, first_failure=False):
        calls, finished = [], []
        items = registration()
        def fake(item, assets, out, sha, lock, done):
            row = item[0]
            calls.append(row["run_id"])
            if first_failure and len(calls) == 1:
                return False
            dest = out/"runs"/row["run_id"]
            dest.mkdir()
            atomic_json(dest/"v7_complete.json", dict(git_sha=sha, config_sha256=row["config_sha256"]))
            finished.append(row["run_id"])
            return True
        def result(*args, **kwargs):
            ok = green and len(finished) >= 12
            return dict(decision="GREEN" if ok else "RED", core_green=ok)
        with (tempfile.TemporaryDirectory() as temp, patch.object(run, "registration", return_value=items),
              patch.object(run,"revision",return_value="a"*40), patch.object(run,"train",fake),
              patch.object(run,"generate",result), patch.object(run,"check_inputs")):
            folder = Path(temp)
            (folder/"PAUSE").touch()
            run.execute(folder,folder,None)
            self.assertFalse(calls)
            (folder/"PAUSE").unlink()
            run.execute(folder,folder,None)
            expected = [f"v7_{c}_{s}" for c,s in CORE+(OPTIONAL if green else [])]
            if first_failure:
                expected = expected[1:12]+expected[:1]+expected[12:]
            self.assertEqual(finished,expected)
            run.execute(folder,folder,None)
            self.assertEqual(finished,expected)
            self.assertEqual(len(calls), len(expected)+int(first_failure))
            status = run.load(folder/"status.json")
            self.assertEqual(status["status"],"manual_review")
            self.assertFalse(status["auto_continue"])

    def test_red_stops(self):
        self.exercise(False)

    def test_green_appends_only_three_after_retry(self):
        self.exercise(True, True)
