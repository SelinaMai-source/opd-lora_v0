"""No GPU or job launch. Simulate a worker handoff, a crash, and an intentional stop."""
import fcntl
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch, Mock

from scripts import acl_nohup as watch


class SupervisorTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        (base / "logs").mkdir()
        self.root = base / "runs/acl_main"
        self.root.mkdir(parents=True)
        self.plan = dict(git_sha="revision", groups=dict.fromkeys(watch.GROUPS, 1))
        self.write("plan.json", self.plan)
        key = hashlib.sha256(b"{}").hexdigest()
        self.write("lambda_decision.json", dict(review_digest=key, selected_lambda=.2))
        self.write("calibration_review.json", dict(review_digest=key))
        (self.root / "queue.lock").touch()

    def write(self, name, value):
        (self.root / name).write_text(json.dumps(value))

    def test_existing_lock_and_orphan(self):
        self.assertFalse(watch.queue_busy(self.root))
        with (self.root / "queue.lock").open("r") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.assertTrue(watch.queue_busy(self.root))
        (self.root / "baselines").mkdir()
        self.write("baselines/status.json", {"test":dict(status="running", attempts=[dict(pid=123)])})
        with patch.object(watch, "alive", return_value=True):
            self.assertEqual(watch.progress(self.root, self.plan["groups"]), (0, [123]))

    def simulate(self, statuses, codes):
        results = [SimpleNamespace(pid=i+1, poll=Mock(return_value=code)) for i, code in enumerate(codes)]
        with patch.object(watch, "progress", side_effect=statuses), \
                patch.object(watch.subprocess, "check_output", return_value="revision"), \
                patch.object(watch.subprocess, "Popen", side_effect=results) as start, \
                patch.object(watch.time, "sleep"), patch("builtins.print"):
            rc = watch.supervise(self.root, self.root)
            return rc, start

    def test_wait_and_restart(self):
        rc, start = self.simulate([(2, [123]), (2, []), (2, []), (2, []), (5, [])], [1, 0])
        self.assertEqual((rc, start.call_count), (0, 2))
        self.assertTrue(start.call_args.kwargs["start_new_session"])
        self.assertEqual(start.call_args.args[0][-2:], ["--selected-lambda", "0.2"])
        self.assertEqual(watch.read(self.root / "supervisor.json")["state"], "completed")

    def test_bounded_failures(self):
        rc, start = self.simulate([(1, [])]*6, [1, 1, 1])
        self.assertEqual((rc, start.call_count), (1, 3))

    def test_manual_stop(self):
        rc, start = self.simulate([(1, []), (2, [])], [0])
        self.assertEqual((rc, start.call_count), (0, 1))
        self.assertEqual(watch.read(self.root / "supervisor.json")["state"], "stopped_at_boundary")

    def test_complete_queue_is_idle(self):
        self.write("report.json", dict(completed=self.plan["groups"]))
        rc, start = self.simulate([(5, [])], [])
        self.assertEqual((rc, start.call_count), (0, 0))

    def test_tampered_review(self):
        self.write("calibration_review.json", {"review_digest": "other"})
        with self.assertRaises(ValueError):
            watch.approval(self.root)
