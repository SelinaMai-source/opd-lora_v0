"""CPU checks for task-order robustness and replay checkpoint compatibility."""
import hashlib
import json
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest

import torch

from core.data import load_continual_stream
from core.v31_state import resume_stage, save_stage
from methods.pgdr import split_train_holdout
from methods.v4_replay import V4Replay
from scripts.v4_order import prepare_order


def fixture(root):
    streams = {}
    for name in ("instrdialog", "instrdialogpp"):
        segments, tasks = [], []
        for sid in range(5):
            rows = [dict(instruction=f"task {sid}", input=str(i), output="yes") for i in range(60 + sid)]
            segments.append(dict(segment_id=sid, segment_name=str(sid), train=rows[:50], eval=rows[50:]))
            tasks.append(dict(task=str(sid), eval_count=10 + sid))
        path = root / name / "stream.json"
        path.parent.mkdir(parents=True)
        data = json.dumps({"stream": segments}).encode()
        path.write_bytes(data)
        streams[name] = dict(path=f"{name}/stream.json", tasks=tasks, stage_count=5, eval_count=60,
                             sha256=hashlib.sha256(data).hexdigest())
    (root / "manifest.json").write_text(json.dumps({"streams": streams}))


def load(root, stream):
    return load_continual_stream(mode="baseline", sample_stream_path=None,
                                 processed_stream_dir=str(root / stream),
                                 processed_stream_file="stream.json").stream


def method(policy="fixed_sddr", scope="compat_replay"):
    return V4Replay({
        "v31": dict(version="v4", policy=policy, target_rho=0.2, seed=456,
                    stream="instrdialog", perturbation=0.0),
        "replay": dict(buffer_k=10, monitor="train_holdout", holdout_n=5, holdout_seed=456),
        "opsd": dict(gate_scope=scope),
        "ce_opsd": dict(lambda_opsd=0.0 if scope == "all" else 0.2),
    })


def advance(m, seg):
    m._training_examples(segment=seg, model=None, lora=None)
    m._memories.append(m._current_memory)
    return m._last_replay_log


class OrderTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root / "original"
        self.dest = self.root / "shuffled"
        fixture(self.src)
        self.meta = prepare_order(self.src, self.dest, 2027)

    def test_registration_and_evaluation_mapping(self):
        state = random.getstate()
        self.assertEqual(prepare_order(self.src, self.dest, 2027), self.meta)
        self.assertEqual(random.getstate(), state)
        self.assertEqual(json.loads((self.dest / "manifest.json").read_text()), self.meta)
        for name, spec in self.meta["streams"].items():
            original, reordered = load(self.src, name), load(self.dest, name)
            order = spec["original_segment_ids"]
            self.assertEqual(sorted(order), list(range(5)))
            self.assertNotEqual(order, sorted(order))
            self.assertEqual(hashlib.sha256((self.dest / spec["path"]).read_bytes()).hexdigest(),
                             spec["sha256"])
            for new, old in enumerate(order):
                self.assertEqual(original[old].sampling_id, old)
                self.assertEqual(reordered[new].sampling_id, old)
                self.assertEqual(reordered[new].segment_id, new)
                self.assertEqual(reordered[new].train, original[old].train)
                self.assertEqual(reordered[new].eval, original[old].eval)
                self.assertEqual(spec["tasks"][new]["eval_count"], len(original[old].eval))

    def test_split_memory_current_order_and_no_future_history(self):
        original, shuffled = load(self.src, "instrdialog"), load(self.dest, "instrdialog")
        for policy, scope in [("fixed_random", "all"), ("fixed_compat_uniform", "all"),
                              ("fixed_sddr", "all"), ("fixed_sddr", "compat_replay"),
                              ("fixed_sddr", "current_compat_replay")]:
            m = method(policy, scope)
            plans = [advance(m, seg) for seg in original]
            m = method(policy, scope)
            for sid, segment in enumerate(shuffled):
                log = advance(m, segment)
                old = segment.original_segment_id
                fit, holdout, ids = split_train_holdout(original[old].train, segment_id=old, seed=456)
                self.assertEqual(m._current_fit, fit)
                self.assertEqual(m._holdouts[sid], holdout)
                self.assertEqual(m._last_audit["original_segment_id"], old)
                self.assertEqual(m._last_audit["holdout_indices"], ids)
                self.assertEqual(log["candidate_task_ids"], list(range(sid)))
                for key in ("memory_plan_sha256", "current_plan_sha256"):
                    self.assertEqual(log[key], plans[old][key])

    def test_boundary_resume_matches_uninterrupted_selection(self):
        model = torch.nn.Linear(2, 2)
        lora = SimpleNamespace(peft_model=model, _optimizer=torch.optim.SGD(model.parameters(), lr=.01),
                               _adapter_steps={})
        for root in (self.src, self.dest):
            stages = load(root, "instrdialog")
            initial = method()
            advance(initial, stages[0])
            checkpoint = self.root / "stage.pt"
            save_stage(checkpoint, lora=lora, method=initial, row_history=[dict(segment_id=0)],
                       strict_best={}, aware_best={}, run_dir=root, config_id="same")
            restored = method()
            resume_stage(checkpoint, lora=lora, method=restored, new_run_dir=root, config_id="same")
            self.assertEqual(advance(initial, stages[1]), advance(restored, stages[1]))
            self.assertEqual(initial._holdouts, restored._holdouts)

    def test_refuse_in_place_or_changed_inputs(self):
        with self.assertRaises(ValueError):
            prepare_order(self.src, self.src, 2027)
        with self.assertRaises(ValueError):
            prepare_order(self.src, self.dest, 2028)
        self.assertEqual(prepare_order(self.src, self.dest, 2027), self.meta)
        (self.src / "instrdialog" / "stream.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "checksum"):
            prepare_order(self.src, self.root / "other", 2027)
