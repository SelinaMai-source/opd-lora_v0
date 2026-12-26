"""CPU checks for the frozen v6-final selectors and actual supervision paths."""
from collections import Counter
from math import ceil
from pathlib import Path
import tempfile
import unittest

import torch
from safetensors.torch import load_file

from core.data import Example, Segment
from methods.pgdr import forgetting_from_accuracies
from methods.rrd import ControlledReplay
from scripts.reproduce import load
from scripts.smoke_v4_cpu import fixture
from scripts.v6_final.protocol import LOCK
from scripts.v6_final.smoke import fixture_config, tiny


def history(code, degraded=True, *, legacy=False):
    cfg = fixture_config(code)
    if legacy:
        cfg.pop("v6_final")
        if code == "D+":
            cfg["v6_method"] = "M+"
    method = ControlledReplay(cfg)
    result = []
    for i in range(12):
        # Alternate format shapes so a compatible-uniform term would bias U3.
        y = "yes" if i % 2 else "the item contains many words"
        data = [Example("ask "+str(i), str(j), y) for j in range(50)]
        segment = Segment(i, str(i), data, [], original_segment_id=37-i)
        method._training_examples(segment=segment, model=None, lora=None)
        result.append(method._last_replay_log)
        method._memories.append(method._current_memory)
        rows, _, _ = forgetting_from_accuracies([(j, 0.) for j in range(i+1)], {0: float(degraded)})
        method._v6_monitor_rows = rows
        method._forgetting_by_segment = {j: row["forgetting"] for j, row in enumerate(rows)}
    return result


class FinalTraining(unittest.TestCase):
    def test_uniform_and_caps(self):
        u, control = history("U3"), history("U3", degraded=False)
        for i, (a, b) in enumerate(zip(u, control)):
            self.assertEqual(a["v6_slots"], b["v6_slots"])
            self.assertEqual(a["sampler"], "uniform")
            self.assertEqual(a["sddr_initial_probabilities"], {k: 1/i for k in range(i)})
        for code in ("U3", "C+", "Cap-only", "D+"):
            changed = 0
            for i, log in enumerate(history(code)):
                counts = Counter(log["initial_draw_stages"])
                limit = max(3, ceil(11/i)) if i else 0
                self.assertEqual(log["sddr_effective_task_cap"], limit)
                self.assertLessEqual(max(log["replay_task_counts"].values(), default=0), limit)
                self.assertEqual(sum(counts.values()), 11 if i else 0)
                excess = sum(max(0, n-limit) for n in counts.values())
                self.assertEqual(log["cap_triggered"], excess > 0)
                self.assertEqual(log["redistributed_slots"], excess)
                changed += excess
            self.assertGreater(changed, 0)

    def test_initial_plans_match_v6(self):
        for code in ("C", "D", "D+"):
            # D+ uses the existing M+ CE sampler and D supervision.
            for new, old in zip(history(code), history(code, legacy=True)):
                for key in ("current_ids", "memory_ids", "v6_slots", "v6_monitor",
                            "sddr_initial_probabilities", "replay_insertion_positions"):
                    self.assertEqual(new[key], old[key])
        for a, b in zip(history("D+"), history("C+")):
            self.assertEqual(a["v6_slots"], b["v6_slots"])
        for a, b in zip(history("C+"), history("Temp-only")):
            self.assertEqual(a["initial_draw_stages"], b["initial_draw_stages"])
        for cfg in load(LOCK/"registered_configs.json").values():
            method = ControlledReplay(cfg)
            if method.code == "D+":
                self.assertEqual((method.tau, method.task_cap, method.supervision,
                                  method.gate_scope, method.lambda_opsd), (.2, 3, "D", "compat_replay", .2))
        bad = fixture_config("C+")
        bad["replay"]["sddr_tau"] = .1
        with self.assertRaises(ValueError):
            ControlledReplay(bad)

    def test_actual_calls_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture(root, acl_main=True)
            first_stage = {}
            for code in ("C", "C+", "U3", "Temp-only", "Cap-only", "D", "D+"):
                out = tiny(fixture_config(code), root, root/code, root/(code+".pt"))
                t = load(out/"segment_001/train_metrics.json")
                probes = t["holdout_audit"]["v6_probes"]
                self.assertEqual([len(v) for v in probes.values()], [5, 5])
                self.assertEqual(probes["0"], load(out/"segment_000/train_metrics.json")[
                    "holdout_audit"]["v6_probes"]["0"])
                first_stage[code] = t
            for k in ("v6_selected", "v6_eligible", "v6_reference_indices", "v6_rollout_tokens"):
                self.assertEqual(first_stage["D+"][k], first_stage["D"][k])
            qwen = next(c for c in load(LOCK/"registered_configs.json").values()
                        if c["v6_method"] == "C+" and c["v31"]["backbone"] == "qwen")
            tiny(qwen, root, root/"tiny_qwen_run", root/"qwen.pt", qwen=True)
            cfg = fixture_config("D+")
            chk = root/"restore.pt"
            with self.assertRaises(InterruptedError):
                tiny(cfg, root, root/"interrupted", chk, interrupt=True)
            actual = tiny(cfg, root, root/"restored", chk)
            expected = root/"D+"/"runs"/cfg["v31"]["run_id"]
            def adapter(run):
                return load_file(str(run/"adapter/adapter_model.safetensors"))
            torch.testing.assert_close(adapter(actual), adapter(expected), rtol=0, atol=0)
            for sid in range(2):
                stage = f"segment_{sid:03d}/train_metrics.json"
                a, b = load(actual/stage), load(expected/stage)
                for key in ("v6_reference_indices", "v6_selected", "v6_effective", "holdout_audit",
                            "v6_rollout_tokens", "replay_log", "train.n_steps"):
                    self.assertEqual(a[key], b[key])
