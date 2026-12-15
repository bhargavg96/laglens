"""Offline contracts plus an opt-in smoke test for an already verified snapshot."""

import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

from laglens.adapter import adapt, adapter_state, load_adapter
from laglens.policy import _prompt
from large.qlora import QLORA, QwenPolicy, load_policy


class Tokenizer:
    unk_token_id = None

    def __call__(self, texts, add_special_tokens):
        if add_special_tokens:
            raise AssertionError("Unexpected special tokens")
        return {"input_ids": [[ord(c) for c in s.rstrip("AB").rstrip()] +
                              ([ord(s[-1])] if s.endswith((" A", " B")) else [])
                              for s in texts]}


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(128, 8)
        self.q_proj = nn.Linear(8, 8)
        self.v_proj = nn.Linear(8, 8)

    def forward(self, input_ids, attention_mask, use_cache):
        if use_cache:
            raise AssertionError("Unexpected KV cache")
        x = (self.embedding(input_ids) * attention_mask[:, :, None]).cumsum(1)
        return SimpleNamespace(last_hidden_state=self.q_proj(x) + self.v_proj(x))


class QLoRATests(unittest.TestCase):
    states = torch.tensor([[0, 1, 0, 2, 2], [1, 200, 1, 1, 0], [0, 255, 1, 0, 1],
                           [1, 92, 0, 2, 2], [0, 99, 1, 1, 1], [0, 1, 0, 2, 2]])

    def test_two_rows_match_the_full_head_and_gradients(self):
        tokenizer = Tokenizer()
        lm = SimpleNamespace(model=Decoder(), lm_head=nn.Linear(8, 128, bias=False))
        policy = adapt(QwenPolicy(lm, tokenizer), 2).eval()
        before = adapter_state(policy)
        scores = policy(self.states)
        self.assertEqual(scores.shape, (6, 2))
        self.assertEqual(scores.dtype, torch.float32)
        self.assertEqual(policy.rows.shape, (2, 8))
        expected = []
        for state in self.states.tolist():
            ids = torch.tensor(tokenizer([_prompt(*state)], False)["input_ids"])
            hidden = lm.model(ids, torch.ones_like(ids), False).last_hidden_state
            expected.append(lm.lm_head(hidden[:, -1])[:, [ord("A"), ord("B")]])
        reference = torch.cat(expected)
        torch.testing.assert_close(scores, reference, atol=2e-5, rtol=1e-5)
        grad = torch.autograd.grad(scores.sum(), policy.lm.q_proj.B)[0]
        full = torch.autograd.grad(reference.sum(), policy.lm.q_proj.B)[0]
        torch.testing.assert_close(grad, full, atol=2e-5, rtol=1e-5)
        self.assertGreater(grad.norm().item(), 0)
        with torch.no_grad():
            policy.lm.q_proj.B.fill_(1)
            self.assertFalse(torch.allclose(scores, policy(self.states)))
            load_adapter(policy, before)
            torch.testing.assert_close(scores, policy(self.states))

    def test_only_pinned_cuda_snapshots(self):
        self.assertEqual(set(QLORA), {"4B", "9B"})
        for spec in QLORA.values():
            self.assertEqual(len(spec["revision"]), 40)
            self.assertEqual(len(spec["sha256"]), 64)
            self.assertEqual(set(spec["files"]), {"config.json", "model.safetensors",
                                                  "tokenizer.json", "tokenizer_config.json"})
        with patch("torch.cuda.is_available", return_value=False), self.assertRaises(RuntimeError):
            load_policy("unused", torch.float16)
        with patch("torch.cuda.is_available", return_value=True), \
                patch("torch.cuda.get_device_capability", return_value=(7, 5)), \
                self.assertRaisesRegex(ValueError, "native bfloat16"):
            load_policy("unused", torch.bfloat16)

    @unittest.skipUnless(os.environ.get("LAGLENS_QLORA_SNAPSHOT"), "optional pinned CUDA checkpoint")
    def test_real_cuda_adapters(self):
        dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
        policy = adapt(load_policy(os.environ["LAGLENS_QLORA_SNAPSHOT"], dtype), 4).eval()
        self.assertEqual(len(adapter_state(policy)), 32)
        scores = policy(self.states.cuda())
        self.assertTrue(torch.isfinite(scores).all())
        scores.sum().backward()
        norm = nn.utils.clip_grad_norm_(policy.parameters(), 1, error_if_nonfinite=True)
        self.assertGreater(norm.item(), 0)
