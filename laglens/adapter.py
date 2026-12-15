"""Small LoRA adapters for a frozen LagLens decoder, without a PEFT dependency."""

import math
from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F


class LoRALinear(nn.Module):
    """Keep the base projection in its original dtype and update in FP32."""

    def __init__(self, base: nn.Linear, rank: int):
        super().__init__()
        self.base = base
        opts = dict(device=base.weight.device, dtype=torch.float32)
        self.A = nn.Parameter(torch.empty(rank, base.in_features, **opts))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank, **opts))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = 2.0  # alpha = 2 * rank

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        with torch.autocast(device_type=x.device.type, enabled=False):
            delta = F.linear(F.linear(x.float(), self.A), self.B)
            return (y.float() + self.scale * delta).to(y.dtype)


def adapt(model: nn.Module, rank: int) -> nn.Module:
    """Call after choosing the base model dtype and device, before the optimizer.

    Llama-style attention uses query and value adapters. The tiny model has
    one fused QKV projection, so its adapter also affects keys.
    """
    if type(rank) is not int or rank < 1:
        raise ValueError("Adapter rank must be a positive integer")
    if any(isinstance(m, LoRALinear) for m in model.modules()):
        raise ValueError("Policy already has adapters")
    targets = [(m, name, layer) for m in model.modules()
               for name, layer in m.named_children()
               if name in {"q_proj", "v_proj", "qkv"} and isinstance(layer, nn.Linear)]
    if not targets:
        raise ValueError("No supported q_proj, v_proj or qkv projections")
    model.requires_grad_(False)
    for parent, name, layer in targets:
        setattr(parent, name, LoRALinear(layer, rank).train(layer.training))
    return model


def _parameters(model: nn.Module) -> dict[str, nn.Parameter]:
    # Actor snapshots have requires_grad=False, but need the same keys for loading.
    params = {f"{path}.{name}": p for path, layer in model.named_modules()
              if isinstance(layer, LoRALinear)
              for name, p in layer.named_parameters(recurse=False)}
    if not params:
        raise ValueError("No adapters found. Call adapt first.")
    return params


def adapter_state(model: nn.Module) -> dict[str, torch.Tensor]:
    """Take an independent CPU snapshot of just the adapter matrices."""
    return {name: p.detach().to(device="cpu", copy=True)
            for name, p in _parameters(model).items()}


@torch.no_grad()
def load_adapter(model: nn.Module, state: Mapping[str, torch.Tensor]) -> nn.Module:
    """Check the entire snapshot before changing any parameters in place."""
    params = _parameters(model)
    if params.keys() != state.keys():
        raise ValueError(f"Adapter key mismatch: {params.keys() ^ state.keys()}")
    for name, p in params.items():
        src = state[name]
        if (not isinstance(src, torch.Tensor) or src.shape != p.shape
                or src.dtype != p.dtype or not torch.isfinite(src).all()):
            raise ValueError(f"Invalid adapter tensor: {name}")
    for name, p in params.items():
        p.copy_(state[name])
    return model
