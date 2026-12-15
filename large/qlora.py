"""Qwen3.5 text-only NF4 backbones for LagLens.

Choose the CUDA math dtype before adding laglens.adapter.adapt(policy, rank).
The eight full-attention blocks expose query and value projections. Leave
the remaining 24 Gated DeltaNet blocks frozen. No vision tower is loaded.
"""

import hashlib
from pathlib import Path

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from laglens.policy import _prompt


# Install alongside a CUDA-enabled PyTorch in a clean Python 3.12 environment.
REQUIREMENTS = [
    "transformers==5.6.1", "accelerate==1.13.0", "bitsandbytes==0.49.2",
    "huggingface-hub==1.8.0", "tokenizers==0.22.2", "safetensors==0.7.0",
    "numpy==2.3.5",
]

_TOKENIZER = {
    "tokenizer.json": "87a7830d63fcf43bf241c3c5242e96e62dd3fdc29224ca26fed8ea333db72de4",
    "tokenizer_config.json": "a12aff1d3756a55879355a3b5ee8f64b7cad7490",
}
_FILES = ["config.json", "model.safetensors", *_TOKENIZER]
QLORA = {
    "4B": dict(
        repo="techwithsergiu/Qwen3.5-text-4B-bnb-4bit",
        revision="70db06548a71a853f12fc10b63d8c0961642ed74", files=_FILES,
        bytes=3_115_043_601,
        sha256="3c0e082991e738d3f3dc0f048d48b40588280e2d6d9dae3e893bf9366979e814",
        config_blob="7940a0682c875eb8b0c45a22607d2ccf684b74dc",
    ),
    "9B": dict(
        repo="techwithsergiu/Qwen3.5-text-9B-bnb-4bit",
        revision="220c703421073067939e7ad5cd733b5a85e07118", files=_FILES,
        bytes=7_640_179_842,
        sha256="bc488058e3c236a104f503d06ac7347741a3e94da6c176efd3e1b4a0324c96a3",
        config_blob="dc5d8ace97006535bb41fd5441402fe91cd2d931",
    ),
}


def _verify_assets(root):
    """The preparation step verifies the multi-GB weight digest once per snapshot."""
    size = (root / "model.safetensors").stat().st_size
    spec = next((s for s in QLORA.values() if size == s["bytes"]), None)
    if spec is None:
        raise ValueError("Expected a pinned 4B or 9B NF4 checkpoint")
    for name, expected in {"config.json": spec["config_blob"], **_TOKENIZER}.items():
        data = (root / name).read_bytes()
        if len(expected) == 40:  # Git blob object ID for an unsharded metadata file
            actual = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        else:
            actual = hashlib.sha256(data).hexdigest()
        if actual != expected:
            raise ValueError(f"Unexpected {name} in {spec['repo']}")


def _encode(tokenizer):
    """Tokenize all possible histories once. This table contains no model outputs."""
    prompts = []
    for ticket in range(256):
        for lane in (0, 1):
            prompts.append(_prompt(lane, ticket, 0, 2, 2))
            prompts.extend(_prompt(lane, ticket, 1, a, bit) for a in (0, 1) for bit in (0, 1))
    ids = tokenizer(prompts, add_special_tokens=False)["input_ids"]
    actions = []
    for suffix in (" A", " B"):
        full = tokenizer([s + suffix for s in prompts], add_special_tokens=False)["input_ids"]
        token = full[0][-1]
        if any(row != prefix + [token] for row, prefix in zip(full, ids, strict=True)):
            raise ValueError(f"Unstable single-token action {suffix!r}")
        actions.append(token)
    if actions[0] == actions[1] or tokenizer.unk_token_id in actions:
        raise ValueError("Expected distinct known actions")
    width = max(map(len, ids))
    inputs = torch.tensor([row + [0] * (width - len(row)) for row in ids])
    lengths = torch.tensor(list(map(len, ids)))
    return inputs, lengths, actions


class QwenPolicy(nn.Module):
    """Recompute hidden states under the current adapters on every decision."""

    def __init__(self, lm, tokenizer):
        super().__init__()
        inputs, lengths, actions = _encode(tokenizer)
        self.lm = lm.model
        # Only these rows enter the constrained softmax. For untied 9B weights
        # the full vocabulary projection can be released after construction.
        head = lm.lm_head.weight
        self.register_buffer("rows", head.detach()[actions].float())
        self.register_buffer("inputs", inputs.to(head.device), persistent=False)
        self.register_buffer("lengths", lengths.to(head.device), persistent=False)

    def _score(self, indices):
        ids, lengths = self.inputs[indices], self.lengths[indices]
        mask = torch.arange(ids.size(1), device=ids.device) < lengths[:, None]
        hidden = self.lm(input_ids=ids, attention_mask=mask.long(), use_cache=False).last_hidden_state
        last = hidden[torch.arange(len(ids), device=ids.device), lengths - 1]
        with torch.autocast(device_type=ids.device.type, enabled=False):
            return nn.functional.linear(last.float(), self.rows)

    def forward(self, states):
        lane, ticket, turn, action, bit = states.T
        index = ticket * 10 + lane * 5 + turn * (1 + 2 * action + bit)
        # Repeated histories share a decision. Indexing back keeps every
        # sampled action and its gradient in the original order.
        unique, inverse = index.unique(return_inverse=True)
        if torch.is_grad_enabled():
            # Non-reentrant checkpointing works with integer inputs and a frozen
            # embedding. Limit simultaneous backward activations on 16 GB GPUs.
            scores = [checkpoint(self._score, rows, use_reentrant=False,
                                 preserve_rng_state=False) for rows in unique.split(4)]
        else:
            # Two prompts can reach at most six distinct decision histories
            # during training. Keep rescoring numerically aligned with that
            # pass while allowing the larger held-out grids to run together.
            size = 4 if len(unique) <= 6 else 16
            scores = [self._score(rows) for rows in unique.split(size)]
        return torch.cat(scores)[inverse]


def load_policy(snapshot_path, dtype):
    """Load a verified local native Qwen3.5 text model on the current CUDA device."""
    if not torch.cuda.is_available():
        raise RuntimeError("QLoRA requires a CUDA GPU")
    if dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("Choose torch.float16 on T4 or torch.bfloat16 on L4")
    if dtype == torch.bfloat16 and torch.cuda.get_device_capability()[0] < 8:
        raise ValueError("This GPU does not support native bfloat16")
    root = Path(snapshot_path)
    _verify_assets(root)
    from bitsandbytes.nn import Linear4bit
    from transformers import AutoConfig, AutoTokenizer, Qwen3_5ForCausalLM

    local = dict(local_files_only=True, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(root, **local)
    config = AutoConfig.from_pretrained(root, **local)
    # These snapshots already contain packed NF4 tensors and their double-quant
    # scales. Override the checkpoint's default BF16 compute dtype on T4.
    config.quantization_config["bnb_4bit_compute_dtype"] = str(dtype).split(".")[-1]
    config.use_cache = False
    lm, info = Qwen3_5ForCausalLM.from_pretrained(
        root, config=config, dtype=dtype, device_map={"": torch.cuda.current_device()},
        local_files_only=True, use_safetensors=True, attn_implementation="sdpa",
        output_loading_info=True,
    )
    if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"Incomplete NF4 model load: {info}")
    for module in lm.modules():
        if isinstance(module, Linear4bit):
            state = module.weight.quant_state
            if state is None or state.quant_type != "nf4" or not state.nested:
                raise ValueError("Expected double-quantized NF4 weights")
            # The packed checkpoint also stores a dequantization output dtype.
            # T4 needs FP16 for both decompression and the subsequent matmul.
            state.dtype = dtype
    targets = [m for name, m in lm.named_modules() if name.endswith((".q_proj", ".v_proj"))]
    if (len(targets) != 16 or any(not isinstance(m, Linear4bit) or m.compute_dtype != dtype
                                  or m.weight.device.type != "cuda" for m in targets)):
        raise ValueError("Expected eight native Qwen3.5 query/value pairs in CUDA NF4")
    policy = QwenPolicy(lm.eval().requires_grad_(False), tokenizer).eval()
    # Includes the logical full-vocabulary head, before retaining two rows.
    policy.source_parameters = sum(
        torch.Size(p.quant_state.shape).numel() if getattr(p, "quant_state", None) is not None
        else p.numel() for p in lm.parameters())
    return policy
