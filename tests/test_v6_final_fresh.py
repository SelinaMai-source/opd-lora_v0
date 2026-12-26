"""CPU checks for E0/E1/E2 separation, metrics, generation budgets and adapter reload."""
from pathlib import Path
import tempfile
import unittest

from core.data import Segment, Example
from core.evaluate import _resolve_eval_max_new_tokens, _eval_segment
from core.models.base_model import build_backbone
from core.models.lora_wrapper import build_lora_wrapper
from core.v4_evaluate import BatchedEvalModel
from scripts.v6_final.fresh import candidates, exclusions, LOCK, read
from scripts.v6_final.fresh_eval import (
    classes, continuation_lengths, normalization, _count_tokens, _load_adapter, _save, _read,
)
from scripts.smoke_v4_cpu import fixture


class FreshTests(unittest.TestCase):
    def test_distinct_keys_and_frozen_coverage(self):
        used = exclusions({name: [{"train": [{"instruction": "x", "input": name}],
                                  "eval": [{"instruction": "x", "input": name+" held"}]}]
                           for name in ("a", "b")})
        items = [" a", " b ", "a held", " b held", "new", "new "]
        source = {"Definition": [" x "], "Instances": [dict(input=v, output=["z"]) for v in items]}
        rows, blocked, duplicate = candidates(source, set().union(*used.values()))
        self.assertEqual(([i for i, _ in rows], blocked, duplicate), ([4], 4, 1))
        locked = read(LOCK)
        self.assertEqual((locked["seed"], locked["fresh_n"], locked["usable_tasks"]), (62027, 1767, 36))
        self.assertEqual(sum(t["fresh_n"] for t in locked["tasks"]), 1767)
        self.assertTrue(all(t["fresh_n"] == min(50, t["pool_n"]) for t in locked["tasks"]))

    def test_modes_and_eos(self):
        examples = [Example("x", "input", "yes")]
        limits = [_resolve_eval_max_new_tokens(max_new_tokens=64, eval_examples=examples,
                  normalization_cfg=normalization(m)) for m in ("E0", "E1", "E2")]
        self.assertEqual(limits, [16, 64, 64])
        self.assertEqual(continuation_lengths([[2, 1, 2, 2], [1, 1, 0, 4]], 2, [2, 4]), [1, 2])
        with self.assertRaises(ValueError):
            normalization("unknown")

    def test_missing_class_and_invalid_prediction(self):
        data = [dict(normalized_gold=y, normalized_prediction=p, num_golds=1, strict_match=y == p)
                for y, p in (("a", "a"), ("b", "a"), ("b", "invalid"))]
        rows, f1, balanced, unknown = classes(["a", "b", "c"], data)
        self.assertEqual([r["support"] for r in rows], [1, 2, 0])
        self.assertIsNone(rows[2]["recall"])
        self.assertAlmostEqual(f1, 1/3)
        self.assertEqual((balanced, unknown), (.5, 1))

    def test_frozen_adapter_and_actual_counts(self):
        import torch
        cfg = dict(r=16, alpha=32, dropout=.05, target_modules=["q_proj", "v_proj"], enabled=True)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture(root, acl_main=True)
            for folder in ("tiny", "tiny_qwen"):
                setting = dict(hf_model_name_or_path=str(root/folder), torch_dtype="float32",
                               device="cpu", max_seq_len=128)
                model = build_backbone(setting, mode="baseline", seed=456)
                adapter = build_lora_wrapper(model, cfg)
                with torch.no_grad():
                    for n, p in model.model.named_parameters():
                        if "lora_B" in n:
                            p.fill_(.01)
                adapter.save_adapter_checkpoint(str(root/folder/"adapter"))
                other = build_backbone(setting, mode="baseline", seed=789)
                _load_adapter(other, cfg, root/folder/"adapter")
                self.assertFalse(any(p.requires_grad for p in other.model.parameters()))
                seg = Segment(0, "toy", [], [Example("answer", "item 0", "yes")])
                outputs = []
                for backbone in (model, other):
                    # The fixture uses a generic tokenizer with an extra BERT input.
                    backbone.tokenizer.model_input_names = ["input_ids", "attention_mask"]
                    wrapped = BatchedEvalModel(backbone, 8)
                    with _count_tokens(backbone.model) as counts:
                        _, _, _, rows = _eval_segment(model=wrapped, segment=seg, segment_id=37,
                            max_new_tokens=64, router=None, lora_bank=None, normalization_cfg=normalization("E0"))
                    outputs.append(rows[0]["raw_generated_output"])
                    self.assertEqual(len(counts), 1)
                    self.assertTrue(1 <= counts[0] <= 16)
                self.assertEqual(outputs[0], outputs[1])
                artifact = root/"task_037.json.gz"
                _save(artifact, dict(rows=rows, counts=counts))
                self.assertEqual(_read(artifact)["counts"], counts)
