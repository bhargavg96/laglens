"""Small MoE routing, NF4 and optimizer checks. No large checkpoint download."""
import importlib.metadata
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from laglens.adapter import adapt
from laglens.task import objective
from large import moe


def _deps():
    try:
        return all(importlib.metadata.version(k) == v for k, v in (
            ("transformers", "5.6.1"), ("bitsandbytes", "0.49.2")))
    except importlib.metadata.PackageNotFoundError:
        return False


class MoEContract(unittest.TestCase):
    def test_assets_and_device(self):
        for size, n in [("20B", 4), ("35B", 26)]:
            spec = moe.MOE[size]
            self.assertEqual(len(spec["weights"]), n)
            self.assertEqual(sum(r["bytes"] for r in spec["weights"].values()), spec["bytes"])
            self.assertTrue(all(len(w["sha256"]) == 64 for w in spec["weights"].values()))
            self.assertEqual(set(spec["files"]), set(spec["weights"]) | set(spec["metadata"]))
            with self.assertRaisesRegex(RuntimeError, "BF16"):
                moe.load_policy("unused", size, torch.float16)

    def test_batched_route_vjp_including_gate_weights(self):
        """Check both expert nonlinearities, repeated experts, and an idle expert."""
        class Bank(torch.nn.Module):
            def __init__(self, n_out, n_in):
                super().__init__()
                self.w = torch.randn(5, n_out, n_in, dtype=torch.float64)
                self.bias = torch.randn(5, n_out, dtype=torch.float64)
                self.inputs, self.outputs = n_in, n_out
                self.packed = self.w

            def decode(self, ids):
                return self.w.index_select(0, ids)

            multiply = moe._ExpertStack.multiply

        for gpt in (True, False):
            gate, down = Bank(6, 4), Bank(4, 3)
            model = moe._Experts(gate, down, gpt=gpt)
            ids = torch.tensor([[1, 2], [1, 4], [0, 2], [2, 1]])
            weights = torch.rand(4, 2, dtype=torch.float64, requires_grad=True)
            x = torch.randn(4, 4, dtype=torch.float64, requires_grad=True)
            got = model(x, ids, weights)
            ref = []
            for t, pair in enumerate(ids):
                y = 0.
                for slot, expert in enumerate(pair):
                    z = gate.w[expert] @ x[t] + gate.bias[expert]
                    if gpt:
                        g = z[::2].clamp(max=7)
                        z = (1 + z[1::2].clamp(-7, 7)) * g * torch.sigmoid(1.702 * g)
                    else:
                        a, b = z.chunk(2)
                        z = torch.nn.functional.silu(a) * b
                    y = y + weights[t, slot] * (down.w[expert] @ z + down.bias[expert])
                ref.append(y)
            ref = torch.stack(ref)
            torch.testing.assert_close(got, ref)
            grad = torch.randn_like(ref)
            torch.testing.assert_close(torch.autograd.grad(got, (x, weights), grad),
                                       torch.autograd.grad(ref, (x, weights), grad))


@unittest.skipUnless(_deps(), "optional pinned QLoRA dependencies")
class PackedExpertTests(unittest.TestCase):
    def test_nested_partial_blocks_and_selection(self):
        from bitsandbytes.functional import dequantize_4bit
        device = torch.device("cpu")
        # Use distinct scales and a partial final nested block per expert.
        packs = [moe._quantize(torch.randn(64, 320) * (i + 1), device) for i in range(5)]
        stack = moe._ExpertStack(5, 64, 320, ((d, s, None) for d, s in packs),
                                 device, bias=False)
        selected = [4, 1, 3]
        ref = torch.stack([dequantize_4bit(*packs[i]) for i in selected])
        torch.testing.assert_close(stack.decode(torch.tensor(selected)), ref, atol=0, rtol=0)
        packs[0][1].quant_type = "fp4"
        with self.assertRaisesRegex(ValueError, "NF4"):
            moe._ExpertStack(5, 64, 320, ((d, s, None) for d, s in packs), device, bias=False)

    def test_gpt_oss_real_nf4_update(self):
        from safetensors.torch import save_file
        from transformers import GptOssConfig
        from transformers.models.gpt_oss.modeling_gpt_oss import GptOssForCausalLM

        cpu = torch.device("cpu")
        with tempfile.TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            torch.manual_seed(47)
            config = GptOssConfig(num_hidden_layers=2, num_local_experts=4, num_experts_per_tok=2,
                                  hidden_size=128, intermediate_size=64, num_attention_heads=2,
                                  num_key_value_heads=1, head_dim=64, vocab_size=128,
                                  rope_parameters={"rope_type": "default"})
            config._attn_implementation = "eager"
            native = GptOssForCausalLM(config).eval()
            root = Path(tmp)
            config.save_pretrained(root)
            weights = {}

            def pack(name, matrix):
                data, state = moe._quantize(matrix.contiguous(), cpu)
                weights[name] = data
                weights.update({name + "." + k: v.clone() for k, v in state.as_dict(packed=True).items()})

            for key, tensor in native.state_dict().items():
                if ".experts." in key:
                    bias = key.endswith("_bias")
                    base = key.removesuffix("_bias") + "s"
                    for i, piece in enumerate(tensor):
                        if bias:
                            weights[f"{base}.{i}.bias"] = piece.clone()
                        else:
                            pack(f"{base}.{i}.weight", piece.T)
                elif "_proj.weight" in key:
                    pack(key, tensor)
                else:
                    weights[key.replace(".mlp.router.", ".mlp.router.linear.")] = tensor
            filename = "tiny.safetensors"
            save_file(weights, root / filename)
            (root / "model.safetensors.index.json").write_text(json.dumps(
                dict(weight_map={k: filename for k in weights})))

            class Tokenizer:
                unk_token_id = None

                def __call__(self, strings, add_special_tokens):
                    # Make each action suffix a single distinct token.
                    return {"input_ids": [list(map(ord, s[:-2] + s[-1] if s.endswith((" A", " B")) else s))
                                           for s in strings]}

            with patch("transformers.AutoTokenizer.from_pretrained", return_value=Tokenizer()):
                policy = moe._assemble(root, {"weights": {filename: {}}}, "20B", cpu)
            self.assertEqual(policy.source_parameters, sum(p.numel() for p in native.parameters()))
            adapt(policy, rank=8)
            before = policy.lm.layers[0].self_attn.q_proj.B.detach().clone()
            optimizer = torch.optim.AdamW(p for p in policy.parameters() if p.requires_grad)
            batch = torch.tensor([[0, 4, 0, 0, 0, -.7, -.7, 1],
                                  [0, 4, 1, 1, 1, -.7, -.7, 0]], dtype=torch.float32)
            from laglens.scale import current_logps
            batch[:, 5:7] = current_logps(policy, batch)
            loss, ratio, ties = objective(policy, batch, 2, .2, 0, 1, False)
            torch.testing.assert_close(ratio, torch.ones_like(ratio))
            loss.backward()
            grads = [p.grad for p in policy.parameters() if p.requires_grad]
            self.assertEqual(len(grads), 8)
            self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in grads))
            self.assertEqual(ties.item(), 0.)
            optimizer.step()
            self.assertFalse(torch.equal(before, policy.lm.layers[0].self_attn.q_proj.B))
