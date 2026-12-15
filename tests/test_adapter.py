import copy
import unittest

import torch
from torch import nn

from laglens.adapter import adapt, adapter_state, load_adapter
from laglens.policy import make_policy


class AdapterTests(unittest.TestCase):
    def test_tiny_training_and_actor_sync(self):
        model = make_policy()
        states = torch.tensor([[0, 7, 0, 2, 2], [1, 31, 1, 1, 0]])
        initial = model(states).detach()
        self.assertIs(adapt(model, rank=4), model)
        torch.testing.assert_close(model(states), initial, rtol=0, atol=0)
        self.assertEqual({n for n, p in model.named_parameters() if p.requires_grad},
                         {"qkv.A", "qkv.B"})
        before = adapter_state(model)
        actor = copy.deepcopy(model).eval().requires_grad_(False)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        nn.functional.cross_entropy(model(states), torch.tensor([0, 1])).backward()
        opt.step()
        self.assertIsNone(model.qkv.base.weight.grad)
        self.assertGreater(model.qkv.B.norm().item(), 0)
        self.assertFalse(before["qkv.B"].requires_grad)
        self.assertEqual(before["qkv.B"].count_nonzero().item(), 0)
        torch.testing.assert_close(actor(states), initial)
        load_adapter(actor, adapter_state(model))
        torch.testing.assert_close(actor(states), model(states))
        restored = adapt(make_policy(), 4)
        restored.load_state_dict(model.state_dict())
        torch.testing.assert_close(restored(states), model(states))

    def test_bfloat16_projections_keep_float_adapters(self):
        m = nn.Module()
        for name in ("q_proj", "k_proj", "v_proj"):
            setattr(m, name, nn.Linear(2, 2, bias=False).bfloat16())
        adapt(m, rank=1)
        self.assertIsInstance(m.k_proj, nn.Linear)
        self.assertFalse(m.k_proj.weight.requires_grad)
        self.assertEqual(set(adapter_state(m)),
                         {"q_proj.A", "q_proj.B", "v_proj.A", "v_proj.B"})
        with torch.no_grad():
            m.q_proj.base.weight.zero_()
            m.q_proj.A.fill_(1)
            m.q_proj.B.fill_(1)
        x = torch.tensor([[1, 2]], dtype=torch.bfloat16)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            y = m.q_proj(x)
        torch.testing.assert_close(y, torch.full_like(x, 6))
        y.sum().backward()
        self.assertEqual(m.q_proj.A.grad.dtype, torch.float32)
        self.assertEqual(m.q_proj.B.grad.dtype, torch.float32)

    def test_invalid_snapshot_does_not_partially_load(self):
        model = adapt(make_policy(), 2)
        original = adapter_state(model)
        a, b = original["qkv.A"], original["qkv.B"]
        for bad in ({"qkv.A": a}, {**original, "extra": a},
                    {"qkv.A": a + 1, "qkv.B": b.T},
                    {"qkv.A": a + 1, "qkv.B": b.double()},
                    {"qkv.A": a + 1, "qkv.B": b + torch.inf}):
            with self.assertRaises(ValueError):
                load_adapter(model, bad)
            torch.testing.assert_close(adapter_state(model), original)

    def test_invalid_setup(self):
        model = make_policy()
        with self.assertRaises(ValueError):
            adapt(model, 0)
        with self.assertRaises(ValueError):
            adapt(nn.Linear(2, 2), 1)
        adapt(model, 2)
        with self.assertRaises(ValueError):
            adapt(model, 2)
