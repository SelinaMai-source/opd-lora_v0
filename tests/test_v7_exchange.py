"""A complete synthetic trajectory with one persistent per-probe loss."""
import csv
import json
import random
import tempfile
import unittest
from pathlib import Path

from methods.jrd import donors, plan
from scripts.v7.audit_exchange import generate, verify_plans


def fixture(root, method):
    folder = root/"runs"/f"v7_{method}_456"
    for i in range(38):
        path = folder / f"segment_{i:03d}"
        path.mkdir(parents=True)
        # A single probe falls after learning task 0. It returns after stage 5.
        probes = {s: {str(k): float(not (s == k == 0 and 1 <= i < 5)) for k in range(5)}
                  for s in range(i+1)}
        scores = {str(s): .2 if s == 0 and 3 <= i <= 5 else 0. for s in range(i)}
        count = min(4, i)

        def slot(pos, sid, idx):
            return dict(position=pos, source=str(sid), stage=sid, eligible=True, encoding=f"seq{idx}",
                        sha256=f"{sid}_{idx}", reference=0, length=8)
        initial = [slot(j, i-count+j%count, (j//count)%10) for j in range(11)] if i else []
        external = {str(d["position"]): {str(s): [1, 2] for s in range(i-count)}
                    for d in donors(456, i, initial)}
        d = plan(456, i, method, initial, scores, external)
        final = initial.copy()
        if d["exchanged"]:
            final[d["donor"]] = slot(d["donor"], int(d["incoming"]), d["memory_index"])
        selected = [j in d["selected"] for j in range(56 if i else 45)]
        log = dict(segment_id=i, replay_insertion_positions=[x["position"] for x in initial],
                   memory_ids=[f"{i}_{k}" for k in range(10)], sddr_effective_task_cap=11,
                   jrd=dict(d, initial=initial, final=final, external=external, scores=scores))
        train = dict(replay_log=log, holdout_audit=dict(original_segment_id=i), v7_probes=probes,
                     v7_effective=selected, v7_selected=selected, v7_prefixes=[dict(position=p) for p in d["selected"]])
        for field, key in (("sha256", "sample_sha256"), ("length", "lengths"),
                           ("reference", "reference_indices"), ("encoding", "encoding_sha256"),
                           ("eligible", "eligible")):
            train["v7_"+key] = [x[field] for x in final]
        (path/"train_metrics.json").write_text(json.dumps(train))
    table = [dict(segment_id=s, accuracy=.9) for s in range(38)]
    (path/"eval_metrics.json").write_text(json.dumps(dict(extra=dict(per_segment_accuracy=table))))
    (folder/"v7_complete.json").write_text("{}")
    return folder


class FrozenAudit(unittest.TestCase):
    def test_leave_one_out_and_same_probe_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folders = [fixture(root, name) for name in ("Local", "Joint", "CE-Swap")]
            for folder in folders:
                self.assertEqual(verify_plans(folder, folder.name.split("_")[1], 456), 38)
            state = random.getstate()
            self.assertEqual(generate(root, root), dict(stages=114, exchanges=2))
            self.assertEqual(state, random.getstate())

            def read(name):
                with (root/f"{name}.csv").open() as f:
                    return list(csv.DictReader(f))
            events = {row["method"]: row for row in read("recovery")}
            self.assertEqual(events["Joint"]["effective_js"], "1")
            self.assertEqual(events["CE-Swap"]["attempted"], "0")
            for row in events.values():
                self.assertEqual((row["task_index"], row["positive_probes"], row["recovered_post"]), ("5","1","1"))
            for row in read("monitor_sensitivity"):
                if row["task_index"] == "5":
                    self.assertEqual(int(row["trials"]), 25)
                    self.assertEqual(int(row["trigger_changes"]), 1)
                    self.assertAlmostEqual(float(row["trigger_stability"]), .96)
                if row["task_index"] == "0":
                    self.assertEqual(row["trigger_stability"], "")
            self.assertTrue(all(row["same_ce_plan"] == "1" for row in read("shadow_decisions")))

    def test_reject_stale_source_and_tampered_memory_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = fixture(Path(tmp), "Joint")
            file = folder/"segment_005/train_metrics.json"
            original = file.read_text()
            for field, wrong in (("incoming","8"), ("memory_index",0), ("actual_gain",0.)):
                t = json.loads(original)
                t["replay_log"]["jrd"][field] = wrong
                file.write_text(json.dumps(t))
                with self.assertRaises(ValueError):
                    verify_plans(folder, "Joint", 456)
