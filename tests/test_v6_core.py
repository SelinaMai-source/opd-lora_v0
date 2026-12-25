"""Exercise task-boundary v6 restoration and PEFT export without model downloads."""
import json
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from safetensors.torch import load_file
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from core.models.lora_wrapper import LoRAConfig, LoRAWrapper
from core.train import run_baseline
from core.utils import make_run_paths
from core.v6_timing import monitor


class TinyRun:
    def __init__(self):
        self._v6_monitor_rows = {}
        self._v6_original_ids = {}
        self._memories = []

    def train_on_segment(self, *, segment, lora, **kwargs):
        sid = segment.segment_id
        self._memories.append(sid)
        ids = torch.randint(0, 16, (2, 8))
        loss = lora.peft_model(input_ids=ids, labels=ids).loss
        loss.backward()
        lora.step_adapter()
        row = {"replay_log": {"history": self._memories.copy()}}
        with monitor(row):
            self._v6_monitor_rows[sid] = random.random()
            self._v6_original_ids[sid] = int(np.random.randint(100))
        return row


def scores(segments_seen, **kwargs):
    rows = [dict(segment_id=s.segment_id, accuracy=1.) for s in segments_seen]
    examples = [dict(source_segment_id=s.segment_id, strict_match=True, task_aware_match=True)
                for s in segments_seen for _ in s.eval]
    return dict(current_score=1., extra=dict(eval_examples=examples, task_aware_score_mean=1.,
                                             per_segment_accuracy=rows))


class ResumeTest(unittest.TestCase):
    def _run(self, folder, checkpoint, interrupted=False):
        random.seed(456)
        np.random.seed(456)
        torch.manual_seed(456)
        model = LlamaForCausalLM(LlamaConfig(vocab_size=16, hidden_size=16, intermediate_size=32,
                                             num_hidden_layers=1, num_attention_heads=2))
        backbone = SimpleNamespace(model=model, _last_lr=2e-4, attach_peft_model=Mock())
        lora = LoRAWrapper(backbone, LoRAConfig(r=4, target_modules=["q_proj", "v_proj"], dropout=.05))
        paths = make_run_paths(str(folder), "phase1", "tiny")
        config = dict(controlled_v6=True, v31=dict(version="v4", execution_identity="tiny"),
                      eval=dict(eval_batch_size=8, examples_per_task=50),
                      output=dict(v31_checkpoint=str(checkpoint)))
        stream = SimpleNamespace(stream=[SimpleNamespace(segment_id=i, segment_name=str(i),
                                                         train=range(50), eval=range(10)) for i in range(2)])
        method = TinyRun()
        def evaluate(**kwargs):
            if interrupted and kwargs["segment_id"] == 1:
                raise InterruptedError
            return scores(**kwargs)
        with patch("core.train._build_baseline_method", return_value=method), \
                patch("core.v4_evaluate.evaluate_stream", side_effect=evaluate):
            result = run_baseline(cfg=config, stream=stream, backbone=backbone, lora=lora,
                                  baseline_name="ce_opsd_replay", run_paths=paths,
                                  logger=Mock(), segment_metrics_rows=[], mode="baseline")
        self.assertEqual(lora._adapter_steps["default"], 2)
        self.assertEqual(method._memories, [0, 1])
        self.assertEqual(result["final"]["eval.bwt"], 0.)
        out = Path(paths.run_dir)
        self.assertEqual(Path(result["final_adapter_dir"]), out / "adapter")
        self.assertTrue((out / "adapter/adapter_config.json").is_file())
        self.assertEqual(len((out / "replay_log.jsonl").read_text().splitlines()), 2)
        for i in range(2):
            stage = out / f"segment_{i:03d}"
            t = json.loads((stage / "train_metrics.json").read_text())
            self.assertGreaterEqual(t["training_seconds"], t["monitor_seconds"])
            self.assertAlmostEqual(t["training_exclusive_seconds"] + t["monitor_seconds"], t["training_seconds"])
            self.assertTrue((out / f"eval_debug/eval_segment_{i:03d}.json.gz").is_file())
        return (method._v6_monitor_rows, method._v6_original_ids,
                load_file(str(out / "adapter/adapter_model.safetensors")))

    def test_resume_after_torn_log_and_after_last_stage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            expected = self._run(root / "straight", root / "straight.pt")
            checkpoint = root / "retry.pt"
            with self.assertRaises(InterruptedError):
                self._run(root / "interrupted", checkpoint, interrupted=True)
            with (root / "interrupted/runs/tiny/replay_log.jsonl").open("a") as handle:
                handle.write('{"torn')
            for attempt in ("resume", "recover_final_export"):
                actual = self._run(root / attempt, checkpoint)
                self.assertEqual(actual[:2], expected[:2])
                torch.testing.assert_close(actual[2], expected[2], atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
