import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from scripts.acl_review import read
from scripts.run_acl_main import clora_amendment, clora_long_stream
from scripts.v4_review import digest


class RecoveryTest(unittest.TestCase):
    def setUp(self):
        case = TemporaryDirectory()
        self.addCleanup(case.cleanup)
        self.root = Path(case.name)
        self.manifest = self.root / "manifest.json"
        self.entries = [dict(method_id=m, stream=s, run_id=f"{m}_{s}_{i}", seed=i,
                             git_sha="original", config_sha256="frozen")
                        for i in (456, 789, 42) for m in ("clora", "sft")
                        for s in ("instrdialogpp", "instrdialog")]
        self.manifest.write_text(json.dumps(self.entries))
        self.status = {r["run_id"]: dict(status="planned", attempts=[]) for r in self.entries}
        self.failed = self.status["clora_instrdialogpp_456"]
        self.failed.update(status="failed", attempts=[{"oom": True, "git_sha": "original"}])

    def amend(self, revision="new"):
        (self.root / "status.json").write_text(json.dumps(self.status))
        return read(clora_amendment(self.root, self.manifest, "original", revision))

    def test_preserves_original_and_only_changes_target_sha(self):
        outcome = self.amend()
        evidence = read(self.root / "clora_amendment.json")
        self.assertEqual(read(self.manifest), self.entries)
        self.assertEqual(digest(self.entries), evidence["original_manifest"])
        self.assertEqual(digest(outcome), evidence["revised_manifest"])
        self.assertEqual(len(evidence["run_ids"]), 3)
        for a, b in zip(self.entries, outcome):
            self.assertEqual(b, dict(a, git_sha="new") if clora_long_stream(a) else a)
        self.failed.update(status="completed")
        self.failed["attempts"].append(dict(git_sha="new"))
        self.assertEqual(self.amend(), outcome)
        with self.assertRaises(ValueError):
            self.amend("different")

    def test_rejects_drift_and_completed_original(self):
        self.failed["attempts"][0]["oom"] = False
        with self.assertRaises(ValueError):
            self.amend()
        self.failed["attempts"][0]["oom"] = True
        self.status["clora_instrdialogpp_42"].update(status="completed", attempts=[dict(git_sha="original")])
        with self.assertRaises(ValueError):
            self.amend()
