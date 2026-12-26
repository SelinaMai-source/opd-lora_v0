import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.artifacts import atomic_json
from scripts.v6_final import protocol as p
from scripts.v6_final.run import Queue, attempt_plan, failure


class FinalProtocolTests(unittest.TestCase):
    def test_exact_schedule(self):
        from collections import Counter
        items = p.registration()
        self.assertEqual(Counter(r["batch"] for r, _, _ in items), {1:3,2:18,3:12,4:6,5:6,6:6})
        self.assertEqual([r["order"] for r, _, _ in items[3:21]], ["C"]*9+["D"]*9)
        self.assertEqual([r["seed"] for r, _, _ in items], list(p.SEEDS)*17)
        cells = p.eval_cells(items)
        self.assertEqual(len({(c["run_id"], c["mode"]) for c in cells}), 153)
        self.assertEqual(sum(c["run_id"].startswith("v6_") for c in cells), 18)
        for row, cfg, ref in items:
            self.assertEqual(cfg["v31"]["training_protocol_id"], "controlled_v6")
            self.assertEqual(cfg["v31"]["backbone"], row["backbone"])
            self.assertEqual(cfg["ce_opsd"]["lambda_opsd"], .2 if row["code"] in ("D","D+") else 0.)
            if row["backbone"] == "qwen":
                self.assertIn("im_start", cfg["model"]["completion_only_response_template"])

    def test_orders_keep_split(self):
        import random
        manifest = p.load(p.LOCK/"order_manifest.json")
        seen = {tuple(range(38))}
        for name, seed in p.ORDERS.items():
            spec = manifest["orders"][name]
            ids = list(range(38))
            random.Random(f"citb-v4:instrdialogpp:{seed}").shuffle(ids)
            self.assertNotIn(tuple(ids), seen)
            seen.add(tuple(ids))
            self.assertEqual([t["original_segment_id"] for t in spec["tasks"]], ids)
            self.assertEqual(sum(t["n_eval"] for t in spec["tasks"]), 1890)
        def sample(i):
            return {"instruction":"i","input":str(i)}
        segments = [dict(segment_id=i, train=list(map(sample, range(50*i,50*i+50))),
                         eval=list(map(sample, range(2000+50*i,2050+50*i-(10 if i==37 else 0)))))
                    for i in range(38)]
        def shuffled():
            return {"stream":[dict(segments[k], segment_id=i, original_segment_id=k) for i,k in enumerate(ids)]}
        p.check_stream({"stream":segments}, shuffled())
        segments[1]["eval"][0] = dict(instruction=" i", input="0 ")
        with self.assertRaisesRegex(ValueError,"leakage"):
            p.check_stream({"stream":segments}, shuffled())

    def test_retry_and_recovery(self):
        with tempfile.TemporaryDirectory() as d:
            work = Path(d)
            a,_ = attempt_plan(work)
            a.mkdir()
            log = a/"worker.log"
            log.write_text("CUDA out of memory")
            self.assertEqual(failure(1,log), "oom")
            log.write_text("ValueError protocol")
            self.assertEqual(failure(1,log), "nontransient")
            self.assertIsNone(failure(0,log))
            atomic_json(a/"attempt.json", {"exit_code":1,"reason":"nontransient"})
            with self.assertRaises(RuntimeError):
                attempt_plan(work)
            atomic_json(a/"attempt.json", {"exit_code":1,"reason":"oom"})
            for i in range(2,4):
                nxt,_ = attempt_plan(work)
                self.assertEqual(nxt.name, f"attempt_{i:03d}")
                nxt.mkdir()
            with self.assertRaises(RuntimeError):
                attempt_plan(work)
            atomic_json(nxt/"attempt.json", {"exit_code":0})
            self.assertEqual(attempt_plan(work), (nxt, {"exit_code":0}))

    @patch("scripts.v6_final.run.revision", return_value="test")
    def test_failed_worker_does_not_end_queue(self, _):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            queue = Queue(root,root,None)
            with patch.object(queue,"train",side_effect=[RuntimeError("fixture"),None]) as call:
                for name in ("one","two"):
                    self.assertTrue(queue.task((dict(run_id=name),None,None),False))
                self.assertEqual(call.call_count,2)
            self.assertEqual(queue.failures[0]["run_id"],"one")
            queue.status("completed_with_errors")
            self.assertFalse(json.loads((root/"status.json").read_text())["auto_continue"])
