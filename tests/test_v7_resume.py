"""Resume the actual Joint loop with tiny offline weights and deterministic test outputs."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from safetensors.torch import load_file
import torch
import yaml

from core.v4_evaluate import evaluate_stream
from scripts.run_v4 import config
from scripts.smoke_v4_cpu import HFCausalLMBackbone, fixture, train


class JointResume(unittest.TestCase):
    def _attempt(self, root, attempt, checkpoint, interrupt=False):
        cfg = config("sddr_replay", "instrdialogpp", 456, "fixture.json", group="shuffled")
        cfg.update(controlled_v7=True, v7_method="Joint")
        cfg["v31"].update(execution_identity="fixed-identity", model_identity="tiny", run_id="toy")
        cfg["output"].update(run_name="toy", save_final_adapter=True, v31_checkpoint=str(checkpoint))
        cfg["paths"].update(processed_stream_dir=str(root), results_dir=str(attempt))
        cfg["model"].update(device="cpu", hf_model_name_or_path=str(root/"tiny"),
                            torch_dtype="float32", gen_max_new_tokens=2, max_seq_len=128)
        cfg["opsd"].update(rollout_max_new_tokens=2, gate_scope="open_replay")
        cfg["replay"].update(sddr_tau=.2, sddr_task_cap=3)
        path = root/"test.yaml"
        path.write_text(yaml.safe_dump(cfg))
        def evaluate(**kwargs):
            if interrupt and kwargs["segment_id"] == 2:
                raise InterruptedError
            return evaluate_stream(**kwargs)

        with (patch.dict(os.environ, OPD_RUN_ROOT=str(attempt)),
              patch.object(sys, "argv", ["train", "--config", str(path)]),
              patch("core.v4_evaluate.evaluate_stream", side_effect=evaluate),
              patch.object(HFCausalLMBackbone, "generate", lambda self, prompts, **kw: ["yes"] * len(prompts)),
              patch.object(HFCausalLMBackbone, "sample_rollouts",
                           lambda self, prompts, **kw: [[4, 2] for _ in prompts]),
              redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO())):
            train()
        folder = attempt/"runs/toy"
        self.assertEqual(len((folder/"replay_log.jsonl").read_text().splitlines()), 3)
        self.assertEqual(len(list((folder/"eval_debug").glob("*.json.gz"))), 3)
        return load_file(str(folder/"adapter/adapter_model.safetensors"))

    def test_resume_joint_optimizer_probes_and_adapter(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture(root)
            d = json.loads((root/"toy.json").read_text())
            extra = json.loads(json.dumps(d["stream"][0]).replace("task 0", "task 2").replace("item 0", "item 2"))
            extra.update(segment_id=2, segment_name="task2_smoke")
            d["stream"].append(extra)
            for i, seg in enumerate(d["stream"]):
                seg["original_segment_id"] = 10 - i
            (root/"fixture.json").write_text(json.dumps(d))
            straight = root/"straight.pt"
            restored = root/"restored.pt"
            expected = self._attempt(root, root/"straight", straight)
            with self.assertRaises(InterruptedError):
                self._attempt(root, root/"broken", restored, interrupt=True)
            state = torch.load(restored, map_location="cpu", weights_only=False)
            self.assertEqual(list(state["method"]["_v7_monitor"]), [0, 1])
            self.assertEqual(len(state["rows"]), 2)
            with (root/"broken/runs/toy/replay_log.jsonl").open("a") as handle:
                handle.write('{"partial')
            for attempt in ("resume", "export_recovery"):
                actual = self._attempt(root, root/attempt, restored)
                torch.testing.assert_close(expected, actual, atol=0, rtol=0)
            left, right = [torch.load(p, map_location="cpu", weights_only=False) for p in (straight, restored)]
            self.assertEqual(len(right["rows"]), 3)
            self.assertEqual(right["config_id"], "fixed-identity")
            self.assertEqual(set(right["method"]["_v7_monitor"]), set(range(3)))
            self.assertEqual(len(right["method"]["_memories"]), 3)
            for key in ("_v7_monitor", "_v7_original_ids", "_holdouts", "_holdout_best", "_forgetting_by_segment"):
                self.assertEqual(left["method"][key], right["method"][key])
            for key in ("optimizer", "torch_rng", "adapter_steps"):
                torch.testing.assert_close(left[key], right[key], atol=0, rtol=0)
            self.assertEqual(left["python_rng"], right["python_rng"])
            np.testing.assert_array_equal(left["numpy_rng"][1], right["numpy_rng"][1])
            self.assertEqual(len(right["method"]["_v7_monitor"][0]["latest"]), 5)
            self.assertEqual(len(right["method"]["_v7_original_ids"]), 3)
            for i in range(3):
                sid = f"segment_{i:03d}"
                a, b = [json.loads((root/k/"runs/toy"/sid/"train_metrics.json").read_text())
                        for k in ("straight", "resume")]
                for key in ("v7_probes", "v7_selected", "v7_encoding_sha256", "replay_log"):
                    self.assertEqual(a[key], b[key])
