"""CPU checks for compact, token-weighted CLoRA cross-entropy on long inputs."""
from pathlib import Path
import tempfile
import unittest

import torch
import torch.nn.functional as F

from baselines.clora.method import CLoRAMethod
from core.causal_lm_metrics import teacher_forced_token_accuracy_shifted
from core.data import Example, Segment
from core.models.base_model import HFCausalLMBackbone, HFCausalLMConfig, _compact_causal_ce
from core.models.lora_wrapper import LoRAConfig, LoRAWrapper
from scripts.smoke_v4_cpu import fixture


class TestCompactCE(unittest.TestCase):
    def test_token_mean_matches_dense_fp32_for_unequal_answers(self):
        # First label, ignored prompt rows, interior masking and right padding.
        labels = torch.tensor([[5, -100, 1, -100, 3, 2], [-100, 2, -100, -100, -100, -100]])
        for dtype in (torch.bfloat16, torch.float32):
            with self.subTest(dtype=dtype):
                logits = torch.randn(2, 6, 11, dtype=dtype, requires_grad=True)
                dense = F.cross_entropy(logits.float()[:, :-1].reshape(-1, 11), labels[:, 1:].reshape(-1))
                expected = torch.autograd.grad(dense, logits)[0]
                compact, acc, count = _compact_causal_ce(logits, labels)
                actual = torch.autograd.grad(compact, logits)[0]
                torch.testing.assert_close(compact, dense)
                torch.testing.assert_close(actual, expected)
                expected_acc, _, n = teacher_forced_token_accuracy_shifted(logits, labels)
                self.assertEqual((acc, count), (expected_acc, n))
                self.assertEqual(count, 4)
                self.assertEqual(compact.dtype, torch.float32)

    def test_prompt_logits_are_excluded_from_saved_ce_tensors(self):
        labels = torch.full((2, 2048), -100)
        labels[0, -3:] = 1
        labels[1, 30] = 2
        logits = torch.randn(2, 2048, 32, dtype=torch.bfloat16, requires_grad=True)
        saved = []

        def record(tensor):
            if tensor.dtype == torch.float32 and tensor.ndim >= 2:
                saved.append(tensor.shape)
            return tensor

        with torch.autograd.graph.saved_tensors_hooks(record, lambda t: t):
            loss, _, n = _compact_causal_ce(logits, labels)
        self.assertEqual(n, 4)
        self.assertTrue(saved and all(tuple(shape) == (4, 32) for shape in saved))
        loss.backward()
        self.assertEqual(int(logits.grad.ne(0).any(dim=-1).sum()), 4)
        with self.assertRaisesRegex(RuntimeError, "next-token"):
            _compact_causal_ce(logits, labels.fill_(-100))

    def test_real_lora_update_keeps_context_dropout_and_regularizer(self):
        def train(path, version, length):
            config = HFCausalLMConfig(str(path), device="cpu", torch_dtype="float32",
                                       mask_eos_token_in_labels=False, mask_all_special_tokens_in_labels=False)
            model = HFCausalLMBackbone(config, seed=456)
            model.tokenizer.model_max_length = 4096
            lora = LoRAWrapper(model, LoRAConfig(r=4, alpha=8, dropout=.05,
                                                target_modules=["q_proj", "v_proj"]))
            model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            calls = []
            grads = []

            def record(module, args, kwargs):
                calls.append((tuple(kwargs["input_ids"].shape), kwargs["labels"] is None))

            model.model.register_forward_pre_hook(record, with_kwargs=True)
            for p in model.model.parameters():
                if p.requires_grad:
                    p.register_hook(lambda g: grads.append(g.detach().clone()))
            method = CLoRAMethod({"v31": {"version": version}, "clora": {"k": 4}})
            examples = [Example("ask", "item " * length, "yes"), Example("ask", "word", "no no")]
            metrics = method.train_on_segment(segment=Segment(0, "task", examples, []), model=model,
                                              lora=lora, lr=.0002, epochs=1, batch_size=2)
            weights = [p.detach().clone() for p in model.model.parameters() if p.requires_grad]
            return metrics, calls, grads, weights, torch.get_rng_state()

        with tempfile.TemporaryDirectory() as folder, torch.random.fork_rng(devices=[]):
            root = Path(folder)
            fixture(root)
            ref, calls, grads, weights, rng = train(root / "tiny", "v3", 2100)
            new, observed, new_grads, new_weights, new_rng = train(root / "tiny", "v4", 2100)
            self.assertEqual(calls, [((2, 2048), False)])
            self.assertEqual(observed, [((2, 2048), True)])
            self.assertEqual(new.pop("clora_compact_ce_batches"), 1)
            self.assertGreater(new["clora_reg_mean"], 0)
            self.assertEqual(new["batches"], 1)
            self.assertEqual(new.pop("active_adapter"), ref.pop("active_adapter"))
            torch.testing.assert_close(new, ref, atol=1e-6, rtol=1e-6)
            self.assertTrue(grads and weights)
            torch.testing.assert_close(new_grads, grads)
            torch.testing.assert_close(new_weights, weights)
            self.assertTrue(torch.equal(rng, new_rng))
            short, observed, *_ = train(root / "tiny", "v4", 16)
            self.assertEqual(short["clora_compact_ce_batches"], 0)
            self.assertFalse(observed[0][1])
