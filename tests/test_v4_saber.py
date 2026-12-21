"""SABER v4 protects full adapter gradients and reports extra updates."""
from unittest import TestCase
from unittest.mock import patch

import torch

from baselines.citb.common import flatten_grads
from baselines.saber.method import SABERMethod
from core.data import Example, Segment


def method():
    return SABERMethod({"v31": {"version": "v4"}, "saber": {"refine_steps": 2}})


class TinyAdapters(torch.nn.Module):
    device = "cpu"

    def __init__(self):
        super().__init__()
        # Register B first to check that gradient layout is consistent.
        self.lora_B = torch.nn.ModuleDict({name: torch.nn.Linear(2, 3, bias=False)
                                           for name in ("old", "new")})
        self.lora_A = torch.nn.ModuleDict({name: torch.nn.Linear(4, 2, bias=False)
                                           for name in ("old", "new")})
        self.active = "old"
        self.capturing = True

    @property
    def peft_model(self):
        return self

    def set_active_adapter(self, name):
        self.active = name

    def get_active_adapter_name(self):
        return self.active

    def compute_supervised_loss(self, pairs, targets):
        a = self.lora_A[self.active].weight
        b = self.lora_B[self.active].weight
        # The old task protects A[0,0]. Refinement can still update B[-1,-1].
        return a[0, 0] + (0.0 if self.capturing else 1.0) * b[-1, -1], {}


class SaberTests(TestCase):
    def test_full_projection_and_last_coordinate(self):
        model = TinyAdapters()
        m = method()
        params = m._adapter_params(model, "old")
        width = sum(p.numel() for _, p in params)
        direction = torch.zeros(width)
        direction[0] = direction[-2] = 1.0
        basis = m._gradient_basis([direction, direction * 3])
        self.assertEqual(basis.shape, (width, 1))
        for _, p in params:
            p.grad = torch.ones_like(p)
        m._project_off_basis(model, "old", basis)
        projected = flatten_grads(params)
        torch.testing.assert_close(projected, torch.ones(width) - direction)
        self.assertAlmostEqual(float(basis.T @ projected), 0, places=5)
        self.assertEqual(projected[-1].item(), 1.0)
        self.assertIsNone(model.lora_A["new"].weight.grad)

    def test_zero_gradient_and_invalid_basis(self):
        model = TinyAdapters()
        m = method()
        params = m._adapter_params(model, "old")
        params[1][1].grad = torch.ones_like(params[1][1])
        before = flatten_grads(params)
        basis = m._gradient_basis([torch.zeros_like(before)])
        self.assertEqual(basis.shape[1], 0)
        m._project_off_basis(model, "old", basis)
        torch.testing.assert_close(flatten_grads(params), before)
        with self.assertRaises(RuntimeError):
            m._project_off_basis(model, "old", torch.ones(4, 1))

    @patch("baselines.saber.method.run_ce_sft", side_effect=lambda **kw: {})
    def test_real_capture_refine_and_extra_budget(self, _fit):
        model = TinyAdapters()
        m = method()
        m._seg_to_adapter = {0: "old", 1: "new"}
        a = model.lora_A["old"].weight
        b = model.lora_B["old"].weight
        old_a, old_b = a.detach().clone(), b.detach().clone()
        for sid in range(2):
            model.capturing = sid == 0
            stage = Segment(sid, str(sid), [Example("task", str(i), "yes") for i in range(10)], [])
            metrics = m.train_on_segment(segment=stage, model=model, lora=model,
                                         lr=2e-4, epochs=1, batch_size=2)
            self.assertEqual(metrics["saber_capture_batches"], 4)
            self.assertEqual(metrics["saber_capture_examples"], 8)
            self.assertEqual(metrics["saber_basis_rank"], 1)
            self.assertEqual(metrics["saber_refine_updates"], 2 * sid)
            self.assertEqual(metrics["saber_refined"], sid)
            self.assertTrue(metrics["saber_oracle"])
        torch.testing.assert_close(a, old_a)
        old_b[-1, -1] -= 2 * m.backward_lr
        torch.testing.assert_close(b, old_b)
        self.assertEqual(model.get_active_adapter_name(), "new")

    def test_previous_protocol_keeps_original_selector_and_basis(self):
        for cfg in ({}, {"v31": {"version": "v3.2"}}):
            legacy = SABERMethod(cfg)
            self.assertFalse(legacy.v4)
            self.assertEqual(legacy._svd_basis(TinyAdapters(), "old").shape, (6, 2))
