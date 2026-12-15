"""Memory-bounded double-NF4 expert layers for the short LagLens histories.

Use native Transformers attention, routing and positional embeddings. Only
the frozen expert projections and the 4-bit linear modules need special
loading. The GPT-OSS source stores separately quantized expert matrices.
The Qwen source is memory-mapped and quantized one expert at a time.
"""
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path

import torch
from torch import nn

from .moe_assets import MOE
from .qlora import QwenPolicy, REQUIREMENTS, _encode


def _state_ok(q, shape):
    if (q is None or q.quant_type != "nf4" or not q.nested or q.blocksize != 64
            or q.state2.blocksize != 256 or tuple(q.shape) != tuple(shape)):
        raise ValueError(f"Expected double-quantized NF4 matrix with shape {shape}")
    q.dtype = torch.bfloat16


class _RoutedLinear(torch.autograd.Function):
    """A frozen linear map needs its transpose for dX, no weight gradients.

    Re-decode small chunks in backward so the graph never holds all dense
    expert matrices. Routing weights and nonlinearities stay in PyTorch.
    """

    @staticmethod
    def forward(ctx, x, stack, live, positions, width):
        ctx.stack, ctx.width = stack, width
        ctx.save_for_backward(live, positions)
        return stack.multiply(x, live, positions, width, transpose=False)

    @staticmethod
    def backward(ctx, grad):
        live, positions = ctx.saved_tensors
        dx = ctx.stack.multiply(grad, live, positions, ctx.width, transpose=True)
        return dx, None, None, None, None


class _ExpertStack(nn.Module):
    """One bank of [expert, output, input] weights, independently packed."""

    def __init__(self, count, outputs, inputs, matrices, device, *, bias):
        super().__init__()
        self.outputs, self.inputs = outputs, inputs
        if inputs % 64:
            raise ValueError("Expected rows aligned to NF4 blocks")
        blocks = inputs * outputs // 64
        nested = (blocks + 255) // 256
        # GPT-OSS matrices can end in a partial nested block. Padding here
        # prevents scales from bleeding into the next expert on decoding.
        def buffer(name, width, dtype):
            self.register_buffer(name, torch.empty(count, width, dtype=dtype, device=device))

        buffer("packed", inputs * outputs // 2, torch.uint8)
        buffer("scales", nested * 256, torch.uint8)
        self.scales.zero_()
        buffer("absmax", nested, torch.float32)
        buffer("offset", 1, torch.float32)
        if bias:
            buffer("bias", outputs, torch.bfloat16)
        else:
            self.bias = None
        for i, (data, state, b) in zip(range(count), matrices, strict=True):
            _state_ok(state, (outputs, inputs))
            if data.dtype != torch.uint8 or (b is not None) != bias:
                raise ValueError("Unexpected expert storage or bias")
            if not i:
                self.register_buffer("code", state.state2.code.to(device=device, copy=True))
            elif not torch.equal(self.code, state.state2.code):
                raise ValueError("Expert nested codebooks do not match")
            self.packed[i].copy_(data.reshape(-1))
            self.scales[i, :blocks].copy_(state.absmax.reshape(-1))
            self.absmax[i].copy_(state.state2.absmax.reshape(-1))
            self.offset[i].copy_(state.offset)
            if bias:
                self.bias[i].copy_(b)

    def decode(self, ids, *, contiguous_start=None):
        from bitsandbytes import functional as bnb

        n = len(ids)

        def take(t):
            if contiguous_start is not None:
                # All expert ids are live and sorted. A view avoids copying
                # the entire bank each time a layer sees every expert.
                return t.narrow(0, contiguous_start, n)
            return t.index_select(0, ids)

        state = bnb.QuantState(absmax=take(self.absmax).flatten(),
                               blocksize=256, dtype=torch.float32, code=self.code)
        scales = bnb.dequantize_blockwise(take(self.scales).flatten(), state)
        scales = scales.view(n, -1)[:, :self.inputs * self.outputs // 64].contiguous()
        scales.add_(take(self.offset))
        state = bnb.QuantState(absmax=scales.flatten(), blocksize=64, quant_type="nf4",
                               shape=torch.Size((n * self.outputs, self.inputs)),
                               dtype=torch.bfloat16)
        packed = take(self.packed).reshape(-1, 1)
        return bnb.dequantize_4bit(packed, state).view(n, self.outputs, self.inputs)

    def multiply(self, x, live, positions, width, *, transpose):
        """Batch the routed tokens. Limit each decoded tile to 128 MiB."""
        cols = self.inputs if transpose else self.outputs
        padded = x.new_zeros((len(live) * width, x.shape[-1]))
        padded.index_copy_(0, positions, x)
        padded = padded.view(len(live), width, -1)
        result = x.new_empty(len(live), width, cols)
        tile = max(1, (128 << 20) // (self.inputs * self.outputs * 2))
        for start in range(0, len(live), tile):
            ids = live[start:start + tile]
            if len(live) == self.packed.shape[0]:
                weight = self.decode(ids, contiguous_start=start)
            else:
                weight = self.decode(ids)
            target = result[start:start + tile]
            torch.bmm(padded[start:start + tile], weight if transpose else weight.transpose(1, 2),
                      out=target)
            if self.bias is not None and not transpose:
                target.add_(self.bias.index_select(0, ids)[:, None, :])
            del weight
        return result.view(-1, cols).index_select(0, positions)


class _Experts(nn.Module):
    """Use native top-k decisions and keep gradients on the route scores."""

    def __init__(self, gate_up, down, *, gpt):
        super().__init__()
        self.gate_up, self.down, self.gpt = gate_up, down, gpt

    def forward(self, hidden_states, indices, weights):
        n, top_k = indices.shape
        # Give every (token, choice) a unique slot in its expert's minibatch.
        flat = indices.flatten()
        live, inverse, counts = torch.unique(flat, sorted=True, return_inverse=True,
                                             return_counts=True)
        width = int(counts.max())
        starts = counts.cumsum(0) - counts
        order = torch.argsort(flat, stable=True)
        positions = inverse * width + order.argsort() - starts[inverse]
        x = hidden_states.repeat_interleave(top_k, dim=0)
        both = _RoutedLinear.apply(x, self.gate_up, live, positions, width)
        if self.gpt:
            # Native GPT-OSS interleaves gate and up and adds 1 to the up branch.
            gate = both[:, ::2].clamp(max=7.0)
            up = both[:, 1::2].clamp(-7.0, 7.0)
            x = (up + 1) * (gate * torch.sigmoid(gate * 1.702))
        else:
            gate, up = both.chunk(2, dim=-1)
            x = nn.functional.silu(gate) * up
        y = _RoutedLinear.apply(x, self.down, live, positions, width)
        return (y.view(n, top_k, -1) * weights[:, :, None]).sum(1).to(hidden_states.dtype)


class _Source:
    """Only safetensors from the pinned index, mapped on CPU and read lazily."""

    def __init__(self, root, spec, stack):
        from safetensors import safe_open
        self.index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
        if set(self.index.values()) != set(spec["weights"]):
            raise ValueError("Index and expected shard set differ")
        self.shards = {name: stack.enter_context(safe_open(root / name, framework="pt", device="cpu"))
                       for name in spec["weights"]}
        self.used = set()

    def __getitem__(self, name):
        self.used.add(name)
        return self.shards[self.index[name]].get_tensor(name)

    def packed(self, key, device):
        from bitsandbytes.functional import QuantState
        stats = {suffix: self[key + "." + suffix] for suffix in (
            "absmax", "quant_map", "nested_absmax", "nested_quant_map",
            "quant_state.bitsandbytes__nf4")}
        return self[key].to(device), QuantState.from_dict(stats, device=device)

    def check(self):
        extra = [k for k in self.index.keys() - self.used
                 if not k.startswith(("model.visual.", "mtp."))]
        if extra:
            raise ValueError(f"Unexpected or unused text weights: {sorted(extra)[:5]}")


def _quantize(w, device):
    from bitsandbytes.functional import quantize_4bit
    return quantize_4bit(w.to(device=device, dtype=torch.bfloat16).contiguous(),
                         quant_type="nf4", blocksize=64, compress_statistics=True)


def _experts(source, prefix, config, gpt, device):
    count = config.num_local_experts if gpt else config.num_experts
    hidden = config.hidden_size
    inner = config.intermediate_size if gpt else config.moe_intermediate_size

    def matrices(name):
        if gpt:
            for i in range(count):
                key = f"{prefix}.{name}s.{i}"
                yield (*source.packed(key + ".weight", device), source[key + ".bias"])
        else:
            # The fused source tensor is an mmap view, never a GPU allocation.
            for matrix in source[f"{prefix}.{name}"].unbind(0):
                yield (*_quantize(matrix, device), None)

    gate = _ExpertStack(count, 2 * inner, hidden, matrices("gate_up_proj"), device, bias=gpt)
    down = _ExpertStack(count, hidden, inner, matrices("down_proj"), device, bias=gpt)
    return _Experts(gate, down, gpt=gpt)


def _linear(source, key, layer, gpt, device):
    from bitsandbytes.nn import Linear4bit, Params4bit
    weight = key + ".weight"
    data, state = (source.packed(weight, device) if gpt else _quantize(source[weight], device))
    _state_ok(state, layer.weight.shape)
    if data.dtype != torch.uint8:
        raise ValueError("Expected packed linear weights")
    linear = Linear4bit(layer.in_features, layer.out_features, bias=False, device="meta",
                        compute_dtype=torch.bfloat16, quant_type="nf4", compress_statistics=True)
    linear.weight = Params4bit(data, requires_grad=False, quant_state=state, blocksize=64,
                               compress_statistics=True, quant_type="nf4", bnb_quantized=True,
                               module=linear)
    linear.quant_state = state
    if layer.bias is not None:
        linear.bias = nn.Parameter(source[key + ".bias"].to(device, torch.bfloat16), requires_grad=False)
    return linear


class _Policy(QwenPolicy):
    """Use the same tokenization, decision readout and checkpointed forward."""

    def __init__(self, model, rows, inputs, lengths):
        nn.Module.__init__(self)
        self.lm = model
        self.register_buffer("rows", rows)
        self.register_buffer("inputs", inputs, persistent=False)
        self.register_buffer("lengths", lengths, persistent=False)


def _decoder(config, gpt, device):
    if gpt:
        from transformers.models.gpt_oss.modeling_gpt_oss import GptOssModel as Model
        config._attn_implementation = "eager"  # preserve attention sinks
    else:
        from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeTextModel as Model
        config._attn_implementation = "sdpa"
    config.use_cache = False
    with torch.device("meta"):
        model = Model(config)
    # Rotary frequencies are non-persistent and absent from the checkpoint.
    model.rotary_emb = type(model.rotary_emb)(config, device=device)
    return model


@torch.no_grad()
def _assemble(root, spec, size, device):
    from bitsandbytes.nn import Linear4bit
    from transformers import AutoConfig, AutoTokenizer
    options = dict(local_files_only=True, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(root, **options)
    inputs, lengths, choices = _encode(tokenizer)
    gpt = size == "20B"
    cfg = AutoConfig.from_pretrained(root, **options)
    config = cfg if gpt else cfg.text_config
    model = _decoder(config, gpt, device)
    logical = sum(p.numel() for p in model.parameters()) + config.vocab_size * config.hidden_size
    prefix = "model." if gpt else "model.language_model."
    expert_params = 0
    with ExitStack() as stack:
        source = _Source(root, spec, stack)
        # Only these exact rows can be queried in the fixed history grid.
        vocab, inputs = torch.unique(inputs, return_inverse=True)
        embedding = source[prefix + "embed_tokens.weight"].index_select(0, vocab)
        model.embed_tokens = nn.Embedding.from_pretrained(embedding.to(device, torch.bfloat16))
        rows = source["lm_head.weight"][choices].to(device, torch.float32)
        for i, layer in enumerate(model.layers):
            path = f"{prefix}layers.{i}.mlp.experts"
            expert_params += sum(p.numel() for p in layer.mlp.experts.parameters() if p.ndim == 3)
            layer.mlp.experts = _experts(source, path, config, gpt, device)
            print(f"NF4 experts {i+1}/{len(model.layers)}", flush=True)
        for path, layer in list(model.named_modules()):
            if isinstance(layer, nn.Linear) and not path.endswith("shared_expert_gate"):
                parent, name = path.rsplit(".", 1)
                setattr(model.get_submodule(parent), name,
                        _linear(source, prefix + path, layer, gpt, device))
        for path, param in list(model.named_parameters()):
            if not param.is_meta:
                continue
            parent, name = path.rsplit(".", 1)
            key = prefix + path
            if gpt:
                key = key.replace(".mlp.router.", ".mlp.router.linear.")
            w = source[key]
            if w.shape != param.shape or not w.is_floating_point():
                raise ValueError(f"Unexpected tensor layout for {key}")
            dtype = torch.float32 if gpt and "norm" in path else torch.bfloat16
            setattr(model.get_submodule(parent), name,
                    nn.Parameter(w.to(device, dtype, copy=True), requires_grad=False))
        source.check()
    targets = [m for name, m in model.named_modules() if name.endswith((".q_proj", ".v_proj"))]
    pairs = len(model.layers) if gpt else config.layer_types.count("full_attention")
    if (not targets or len(targets) != 2 * pairs
            or any(not isinstance(m, Linear4bit) for m in targets)
            or any(t.device != device for t in (*model.parameters(), *model.buffers()))):
        raise ValueError("Incomplete NF4 attention or unresolved tensors")
    policy = _Policy(model, rows, inputs.to(device), lengths.to(device)).eval().requires_grad_(False)
    policy.source_parameters = logical
    policy.packed_expert_parameters = expert_params
    return policy


def load_policy(path, model_size, dtype):
    """Load a shard-verified snapshot. The caller subsequently applies adapt()."""
    if (dtype != torch.bfloat16 or not torch.cuda.is_available()
            or torch.cuda.get_device_capability()[0] < 8 or not torch.cuda.is_bf16_supported()):
        raise RuntimeError("MoE QLoRA requires native CUDA BF16. Select an L4 runtime.")
    root, spec = Path(path), MOE[model_size]
    for name, expected in spec["metadata"].items():
        raw = (root / name).read_bytes()
        actual = (hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
                  if len(expected) == 40 else hashlib.sha256(raw).hexdigest())
        if actual != expected:
            raise ValueError(f"Invalid {name} metadata")
    for name, record in spec["weights"].items():
        if (root / name).stat().st_size != record["bytes"]:
            raise ValueError(f"Unexpected checkpoint size for {name}")
    policy = _assemble(root, spec, model_size, torch.device("cuda", torch.cuda.current_device()))
    expected = {"20B": (24, 32), "35B": (40, 256)}[model_size]
    if len(policy.lm.layers) != expected[0] or any(
            layer.mlp.experts.gate_up.packed.shape[0] != expected[1] for layer in policy.lm.layers):
        raise ValueError("Unexpected expert layout")
    return policy
