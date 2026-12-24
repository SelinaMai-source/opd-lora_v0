"""No external models or GPU required."""
from types import SimpleNamespace
import unittest

from core.data import Example, Segment
from core.evaluate import evaluate_stream as reference_evaluation
from core.v4_evaluate import BatchedEvalModel, evaluate_stream
from scripts.prepare_v4_citb import extend_eval


class _Tokenizer:
    padding_side = "right"

    def apply_chat_template(self, messages, **kwargs):
        return messages[0]["content"]


class _Model:
    def __init__(self):
        self.tokenizer = _Tokenizer()
        self.calls = []

    def generate(self, prompts, max_new_tokens=64, num_beams=1, do_sample=False):
        self.calls.append((len(prompts), self.tokenizer.padding_side, max_new_tokens, num_beams, do_sample))
        return [p.split()[-1] for p in prompts]


class TestV4Evaluation(unittest.TestCase):
    def test_left_padding_greedy_order_multiref_and_scores(self):
        examples = [Example("Echo the final word", "text " * i + str(i), "bad", ["bad", str(i)])
                    for i in range(5)]
        task = Segment(0, "numbers", [], examples)
        model = _Model()
        params = dict(segments_seen=[task], segment_id=0, return_eval_examples=True)
        result = evaluate_stream(model=model, eval_batch_size=2, **params)
        self.assertEqual(result, reference_evaluation(model=_Model(), **params))
        self.assertEqual(result["current_score"], 1.0)
        self.assertEqual(model.calls, [(n, "left", 16, 1, False) for n in [2, 2, 1]])
        self.assertEqual(model.tokenizer.padding_side, "right")

    def test_failure_restores_padding(self):
        model = _Model()
        model.generate = lambda *a, **k: []
        with self.assertRaises(RuntimeError):
            BatchedEvalModel(model, 1).generate(["input"])
        self.assertEqual(model.tokenizer.padding_side, "right")
        with self.assertRaises(ValueError):
            BatchedEvalModel(model, 0)

    def test_oom_halves_unsatisfied_batch_without_skipping_oracles(self):
        from unittest.mock import patch
        import torch
        from baselines.lit_common import install_oracle_eval_hook

        model = _Model()
        active = []
        lora = SimpleNamespace(list_adapters=lambda: ["adapter0", "adapter1"], set_active_adapter=active.append)
        install_oracle_eval_hook(SimpleNamespace(_lora=lora), model, lambda seg: f"adapter{seg.segment_id}")
        generate = model.generate
        calls = []

        def limited(prompts, **kwargs):
            calls.append((len(prompts), active[-1]))
            if len(prompts) > 2:
                raise torch.cuda.OutOfMemoryError("simulated CUDA OOM")
            return generate(prompts, **kwargs)

        model.generate = limited
        examples = [Example("Echo", str(i), str(i)) for i in range(5)]
        tasks = [Segment(i, f"task{i}", [], examples) for i in range(2)]
        with patch("torch.cuda.empty_cache") as release:
            result = evaluate_stream(model=model, eval_batch_size=4, segments_seen=tasks, segment_id=1)
            release.assert_called_once()
        self.assertEqual(result["extra"]["v4_eval_oom_retries"], [{"failed_size": 4, "new_size": 2}])
        self.assertEqual(result["extra"]["num_eval_examples"], 10)
        self.assertEqual(result["seen_avg_score"], 1.0)
        self.assertEqual(active, ["adapter0", "adapter1"])
        self.assertEqual(calls, [(4, "adapter0")] + [(n, a) for a in active for n in (2, 2, 1)])

    def test_oom_singleton_is_reported(self):
        import torch

        def oom(*args, **kwargs):
            raise torch.cuda.OutOfMemoryError("unrecoverable")

        model = _Model()
        model.generate = oom
        with self.assertRaises(torch.cuda.OutOfMemoryError):
            BatchedEvalModel(model, 8).generate(["one"])
        self.assertEqual(model.tokenizer.padding_side, "right")

    def test_preserve_original_prefix_and_remove_overlaps(self):
        raw = {"Definition": ["task"], "Instances": [
            {"input": str(i), "output": ["yes", "no", "yes"]} for i in range(92)
        ]}
        original = [{"instruction": "task", "input": str(i), "outputs": ["yes", "no"], "output": "yes"}
                    for i in range(10)]
        segment = {"segment_name": "tiny", "eval": original}
        training = {("task", str(i)) for i in range(20, 70)}
        rows, audit = extend_eval(segment, raw, training)
        self.assertEqual(rows[:10], original)
        self.assertEqual(len(rows), 42)
        self.assertEqual(audit["source_indices"], list(range(20)) + list(range(70, 92)))
        with self.assertRaises(ValueError):
            extend_eval(segment, raw, {("task", "2")})


if __name__ == "__main__":
    unittest.main()
