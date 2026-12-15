"""CPU coverage for the small-data Qwen MoE NF4 conversion and RL path."""
from importlib import metadata
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from laglens.adapter import adapt, adapter_state
from laglens.scale import current_logps
from laglens.task import objective, verify
from large.moe_assets import MOE


def has_moe_stack():
    try:
        return (metadata.version("bitsandbytes") == "0.49.2"
                and metadata.version("transformers") == "5.6.1")
    except metadata.PackageNotFoundError:
        return False


class Tokenizer:
    unk_token_id = None

    def __call__(self, prompts, add_special_tokens):
        if add_special_tokens:
            raise AssertionError("Unexpected special tokens")
        return {"input_ids": [[sum(word.encode()) % 127 for word in p.split()] for p in prompts]}


def tiny_source(root):
    """BF16 checkpoint with the source key layout, including ignored vision and MTP keys."""
    from safetensors.torch import save_file
    from transformers import Qwen3_5MoeConfig, Qwen3_5MoeForCausalLM

    cfg = Qwen3_5MoeConfig(text_config=dict(
        hidden_size=256, head_dim=64, vocab_size=128, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=1, num_experts=4, num_experts_per_tok=2,
        moe_intermediate_size=64, shared_expert_intermediate_size=64,
        linear_num_key_heads=2, linear_num_value_heads=4,
        linear_key_head_dim=64, linear_value_head_dim=64,
        rope_parameters=dict(rope_type="default", rope_theta=1e7, partial_rotary_factor=.25,
                             mrope_interleaved=True, mrope_section=[3, 3, 2])))
    cfg.save_pretrained(root)
    cfg.text_config._attn_implementation = "sdpa"
    model = Qwen3_5MoeForCausalLM(cfg.text_config).eval().requires_grad_(False)
    for weight in model.parameters():
        # Preserve FP32 rotary frequencies, which are generated outside the shards.
        weight.data = weight.to(torch.bfloat16)
    state = {k.replace("model.", "model.language_model.", 1): v
             for k, v in model.state_dict().items()}
    state["model.visual.dummy"] = torch.zeros(1, dtype=torch.bfloat16)
    state["mtp.dummy"] = torch.zeros(1, dtype=torch.bfloat16)
    mapping = {}
    files = {}
    for i in range(2):
        name = f"model-{i+1:05d}-of-00002.safetensors"
        rows = {k: state[k] for k in list(state)[i::2]}
        save_file(rows, root / name)
        mapping.update(dict.fromkeys(rows, name))
        files[name] = {}
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))
    return files, model


@torch.no_grad()
def native_reference(model):
    """Decode each weight separately and run the original Transformers experts."""
    from bitsandbytes.functional import dequantize_4bit, quantize_4bit
    from large.qlora import QwenPolicy

    def rounded(x):
        return dequantize_4bit(*quantize_4bit(x, quant_type="nf4", compress_statistics=True))

    for path, layer in model.model.named_modules():
        if isinstance(layer, torch.nn.Linear) and not path.endswith("shared_expert_gate"):
            layer.weight.copy_(rounded(layer.weight))
        elif path.endswith(".mlp.experts"):
            for projection in (layer.gate_up_proj, layer.down_proj):
                for expert in projection:
                    expert.copy_(rounded(expert))
    return QwenPolicy(model, Tokenizer()).eval()


class AssetTests(unittest.TestCase):
    def test_pinned_shards(self):
        for size, count, total in (("20B", 4, 12_525_742_660), ("35B", 26, 71_903_776_776)):
            spec = MOE[size]
            self.assertEqual(spec["bytes"], total)
            self.assertEqual(len(spec["weights"]), count)
            self.assertRegex(spec["revision"], r"^[0-9a-f]{40}$")
            self.assertCountEqual(spec["files"], [*spec["metadata"], *spec["weights"]])
            for row in spec["weights"].values():
                self.assertRegex(row["sha256"], r"^[0-9a-f]{64}$")
            for digest in spec["metadata"].values():
                self.assertRegex(digest, r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$")

    @unittest.skipUnless(has_moe_stack(), "optional pinned bitsandbytes and Transformers stack")
    def test_sharded_native_expert_policy_update(self):
        from large.moe import _assemble

        with tempfile.TemporaryDirectory() as folder, torch.random.fork_rng(devices=[]):
            torch.manual_seed(71)
            root = Path(folder)
            files, native = tiny_source(root)
            spec = dict(weights=files)
            with patch("transformers.AutoTokenizer.from_pretrained", return_value=Tokenizer()):
                base = _assemble(root, spec=spec, size="35B", device=torch.device("cpu"))
            self.assertEqual(base.source_parameters, sum(p.numel() for p in native.parameters()))
            states = torch.tensor([[0, 7, 0, 2, 2], [1, 203, 1, 1, 0], [0, 99, 1, 0, 1]])
            with torch.no_grad():
                expected = native_reference(native)(states)
                torch.testing.assert_close(base(states), expected, atol=.003, rtol=.02)
            model = adapt(base, 8).eval()
            before = adapter_state(model)
            self.assertEqual(len(before), 4)  # one Q/V pair after three DeltaNet layers
            # Enumerate all A/B decision pairs on lane A with an initially hidden zero.
            batch = torch.zeros((4, 8))
            batch[:, 2] = batch[:, 3] = torch.tensor([0, 0, 1, 1])
            batch[:, 4] = torch.tensor([0, 1, 0, 1])
            batch[:, 7] = verify(batch[:, 0].long(), batch[:, 3].long(),
                                 batch[:, 2].long(), batch[:, 4].long())
            batch[:, 5:7] = current_logps(model, batch)
            loss, ratio, ties = objective(model, batch, 4, .2, 0, 1, False)
            self.assertEqual(ties.item(), 0)
            torch.testing.assert_close(ratio, torch.ones_like(ratio))
            params = [p for p in model.parameters() if p.requires_grad]
            optimizer = torch.optim.AdamW(params, lr=1e-4)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            optimizer.step()
            after = adapter_state(model)
            for name in before:
                if name.endswith(".B"):
                    self.assertFalse(torch.equal(before[name], after[name]), name)
