"""Two-action causal policies for LagLens.

Each row is (lane, ticket, turn, previous action, observed bit). Lane, turn
and actions are binary, tickets are 0..255, and 2 marks an unknown. Turn 0
cannot read a future tool choice or observation. Both backends return raw
logits for A and B so sampling and scoring use the same constrained support.
"""

import torch
from torch import nn
from torch.nn import functional as F


class TinyPolicy(nn.Module):
    """Single pre-norm decoder block over five discrete tokens."""

    def __init__(self):
        super().__init__()
        d = 32
        self.tokens = nn.ModuleList(nn.Embedding(n, d) for n in (256, 2, 3, 3, 2))
        self.positions = nn.Parameter(torch.randn(5, d) * 0.02)
        self.norm = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ff = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d)
        )
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2, bias=False))
        for table in self.tokens:
            nn.init.normal_(table.weight, std=0.02)
        nn.init.normal_(self.head[-1].weight, std=0.01)

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        lane, ticket, turn, action, bit = states.unbind(1)
        hidden = turn == 0
        fields = (ticket, turn, action.masked_fill(hidden, 2), bit.masked_fill(hidden, 2), lane)
        x = torch.stack([table(t) for table, t in zip(self.tokens, fields)], dim=1)
        x = x + self.positions
        # Four heads with eight channels each. Only the last token makes a decision.
        q, k, v = self.qkv(self.norm(x)).view(len(x), 5, 3, 4, 8).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        last = x[:, -1] + self.proj(y[:, :, -1].flatten(1))
        return self.head(last + self.ff(last))


def _prompt(lane: int, ticket: int, turn: int, action: int, bit: int) -> str:
    """Plain completion format, with no chat template or added special tokens."""
    rule = (
        "Choose tool B. Report 0 as B and 1 as A."
        if lane else "Choose tool A. Report 0 as A and 1 as B."
    )
    request = (
        f"Tool {'AB'[action]} returned {bit}. Report the result."
        if turn else "Which tool?"
    )
    return f"Ticket {ticket}. {rule}\n{request}\nReply:"


class LanguagePolicy(nn.Module):
    """A locally available HF causal LM, trained on two constrained decisions.

    The tokenizer must append each of ' A' and ' B' to the literal 'Reply:'
    suffix as one distinct, known token without re-encoding the prefix.
    """

    def __init__(self, model: str, dtype=torch.float32):
        super().__init__()
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(
            model, local_files_only=True, trust_remote_code=False
        )
        self.choices = self._choice_ids()
        self.lm = AutoModelForCausalLM.from_pretrained(
            model, local_files_only=True, trust_remote_code=False, torch_dtype=dtype,
            use_safetensors=True
        ).eval()

    def _choice_ids(self) -> list[int]:
        prompt = _prompt(0, 0, 0, 2, 2)
        ids = self.tokenizer(
            [prompt, prompt + " A", prompt + " B"], add_special_tokens=False
        )["input_ids"]
        prefix, a, b = ids
        if (a[:-1] != prefix or b[:-1] != prefix or not a or not b
                or a[-1] == b[-1] or self.tokenizer.unk_token_id in (a[-1], b[-1])):
            raise ValueError("Expected distinct, single-token continuations ' A' and ' B'")
        return [a[-1], b[-1]]

    def train(self, mode=True):
        super().train(mode)
        # Disable dropout even on the learner. Gradients still flow in eval mode.
        self.lm.eval()
        return self

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        prompts = [_prompt(*row) for row in states.tolist()]
        ids = self.tokenizer(prompts, add_special_tokens=False)["input_ids"]
        # Right-pad manually so the checkpoint needs no designated pad token.
        width = max(map(len, ids))
        inputs = torch.tensor([row + [0] * (width - len(row)) for row in ids],
                              device=states.device)
        lengths = torch.tensor(list(map(len, ids)), device=states.device)
        mask = torch.arange(width, device=states.device) < lengths[:, None]
        logits = self.lm(input_ids=inputs, attention_mask=mask.long(), use_cache=False).logits
        return logits[torch.arange(len(ids), device=states.device), lengths - 1][:, self.choices]


def make_policy(model: str = "tiny") -> nn.Module:
    """Use the built-in decoder or a local HF directory or cached model ID."""
    return TinyPolicy() if model == "tiny" else LanguagePolicy(model)


@torch.no_grad()
def quantize_(model: nn.Module, bits: int) -> nn.Module:
    """Round Linear weights in place on a rollout copy, retaining floating storage.

    One symmetric scale per output channel. Tied weights stay tied, so rounding
    an LM head can also change its shared input embedding. No kernels change.
    """
    if bits == 0:
        return model
    if bits not in (4, 8):
        raise ValueError("bits must be 0, 4 or 8")
    limit = (1 << (bits - 1)) - 1
    for layer in model.modules():
        if isinstance(layer, nn.Linear):
            for rows in layer.weight.split(1024):
                fp = rows.float()
                scale = fp.abs().amax(dim=1, keepdim=True) / limit
                scale.masked_fill_(scale == 0, 1)
                rows.copy_((fp / scale).round().clamp_(-limit, limit) * scale)
    return model
