import unittest

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from baselines.sdft.ema import STUDENT, TEACHER, SDFTEMAMethod, forward_kl
from core.models.lora_wrapper import LoRAConfig, LoRAWrapper
from scripts.v31_matrix import matrix


class TinyBackbone:
    def __init__(self):
        self.device = torch.device("cpu")
        self.model = LlamaForCausalLM(LlamaConfig(
            vocab_size=32, hidden_size=16, num_hidden_layers=1, intermediate_size=32,
            num_attention_heads=4, num_key_value_heads=4,
        ))

    def attach_peft_model(self, model):
        self.model = model


class TestSDFTEMA(unittest.TestCase):
    def test_named_ema_teacher_is_frozen_and_starts_from_student(self):
        lora = LoRAWrapper(TinyBackbone(), LoRAConfig(r=2, alpha=4, target_modules=["q_proj", "v_proj"]))
        config = next(cfg for _, cfg in matrix() if cfg["v31"]["policy"] == "sdft")
        method = SDFTEMAMethod(config)
        method.prepare_adapters(lora)
        student, teacher = method._parameters(lora)
        self.assertEqual(lora.get_active_adapter_name(), STUDENT)
        self.assertTrue(all(torch.equal(student[name], teacher[name]) for name in student))
        optimizer_ids = {id(p) for group in lora._optimizer.param_groups for p in group["params"]}
        self.assertEqual(optimizer_ids, {id(p) for p in student.values()})
        with torch.no_grad():
            name = next(iter(student))
            before = teacher[name].clone()
            student[name].add_(2)
        method.update_teacher(lora)
        torch.testing.assert_close(teacher[name], before + 0.02, rtol=1e-5, atol=1e-6)
        lora.set_active_adapter(TEACHER)
        self.assertFalse(any(p.requires_grad for p in teacher.values()))
        lora.set_active_adapter(STUDENT)
        self.assertTrue(all(p.requires_grad for p in student.values()))
        self.assertTrue(all(p.grad is None for p in teacher.values()))

    def test_forward_kl_direction_and_completion_average(self):
        t = torch.tensor([[0.75, 0.25], [0.5, 0.5]])
        s = torch.tensor([[0.25, 0.75], [0.5, 0.5]])
        self.assertAlmostEqual(forward_kl(t.log(), s.log()).item(), 0.25 * torch.log(torch.tensor(3.)).item())
