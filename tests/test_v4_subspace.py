"""Small CPU matrices exercise the actual masks, projections and rank updates."""
import unittest

import torch
from torch import nn

from baselines.v4_subspace import (_constrain, _denoise, _factor_core, _protected,
                                   _update_sketch, build_subspace)
from core.data import Example, Segment


class _LoRALayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.base_layer = nn.Linear(8, 8, bias=False)
        self.base_layer.requires_grad_(False)
        self.lora_A = nn.ModuleDict({"default": nn.Linear(8, 4, bias=False)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(4, 8, bias=False)})
        nn.init.zeros_(self.lora_B["default"].weight)

    def forward(self, x):
        return self.base_layer(x) + self.lora_B["default"](self.lora_A["default"](x))


class _Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([_LoRALayer(), _LoRALayer()])

    def forward(self, x, attention_mask):
        for layer in self.layers:
            x = layer(x)
        return x


class _Fixture:
    def __init__(self):
        self.peft_model = _Network()
        self._optimizer = torch.optim.AdamW(self.peft_model.parameters(), lr=0.01)
        self.presentations = 0

    def get_active_adapter_name(self):
        return "default"

    def compute_supervised_loss(self, pairs, targets):
        self.presentations += len(pairs)
        # All rows but the final token are valid.
        tokens = torch.randn(len(pairs), 5, 8)
        mask = torch.ones(len(pairs), 5)
        mask[:, -1] = 0
        logits = self.peft_model(tokens, attention_mask=mask)
        loss = (logits[:, :-1] - 1).square().mean()
        return loss, {"train_loss": loss.detach().item()}

    def step_adapter(self):
        self._optimizer.step()
        self._optimizer.zero_grad(set_to_none=True)
        return {"grad_norm": 1.0, "lr": 0.01}


class TestSubspace(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)

    def test_implicit_operator_and_rank_one(self):
        a = torch.randn(4, 9)
        b = torch.zeros(8, 4)
        b[0, 0] = 1
        target = b @ a
        left, middle, right = _factor_core(b, a)
        torch.testing.assert_close(left @ middle @ right, target)
        _denoise(a, b, a.clone(), torch.zeros_like(b),
                 torch.eye(8)[:, :4], torch.Generator().manual_seed(12))
        torch.testing.assert_close(b @ a, target, atol=1e-5, rtol=1e-5)
        self.assertTrue((a.norm(dim=1) > 0).all())

    def test_rank_search_can_discard_unaligned_directions(self):
        # Only one dominant coordinate lies in the frozen reference span.
        a = torch.eye(4, 9)
        b = torch.zeros(9, 4)
        b[0, 0] = 100
        b[4:, 1:] = torch.eye(5, 3)
        rank = _denoise(a, b, a.clone(), torch.zeros_like(b),
                        torch.eye(9)[:, :4], torch.Generator().manual_seed(0))
        self.assertEqual(rank, 1)
        self.assertEqual(int(torch.linalg.matrix_rank(b @ a)), 1)

    def test_mask_projection_and_accumulation(self):
        sketch = _update_sketch(None, torch.eye(6)[:2], 5)
        sketch = _update_sketch(sketch, torch.eye(6)[1:4], 5)
        protected = _protected(sketch, 1e-6, 0.3)
        update = _constrain(torch.ones(2, 6), torch.tensor([True, False]), protected)
        torch.testing.assert_close(update, torch.tensor([[0., 0., 0., 0., 1., 1.], [0.] * 6]))

    def test_two_stages_fixed_budget_and_frozen_base(self):
        for name in ("slora", "parsp"):
            with self.subTest(method=name):
                proxy = _Fixture()
                method = build_subspace({"v31": {"seed": 42, "policy": name}})
                base = [layer.base_layer.weight.detach().clone() for layer in proxy.peft_model.layers]
                for i in range(2):
                    stage = Segment(i, f"task{i}", [Example("task", str(j), "ok") for j in range(3)], [])
                    method.on_segment_start(segment=stage, model=proxy, lora=proxy)
                    stats = method.train_on_segment(segment=stage, model=proxy, lora=proxy, lr=0.01,
                                                    epochs=1, batch_size=2)
                    self.assertEqual(stats["batches"], 2)
                    if name == "slora":
                        self.assertTrue(1 <= stats["slora_mean_selected_rank"] <= 4)
                    else:
                        self.assertEqual(stats["parsp_projected_matrices"], 4 * i)
                        self.assertLess(stats["parsp_active_rows"], stats["parsp_total_rows"])
                self.assertEqual(proxy.presentations, 6)
                for layer, before in zip(proxy.peft_model.layers, base):
                    torch.testing.assert_close(layer.base_layer.weight, before)
                    self.assertFalse(layer._forward_hooks)
                    self.assertFalse(layer.lora_A["default"]._forward_pre_hooks)
                self.assertTrue(any(layer.lora_B["default"].weight.abs().sum() > 0
                                    for layer in proxy.peft_model.layers))


if __name__ == "__main__":
    unittest.main()
