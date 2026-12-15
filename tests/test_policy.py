import importlib.util
import tempfile
import unittest

import torch
from torch import nn

from laglens.policy import make_policy, quantize_


class PolicyTests(unittest.TestCase):
    def test_tiny_actions_and_gradients(self):
        policy = make_policy()
        self.assertLess(sum(p.numel() for p in policy.parameters()), 50_000)
        states = torch.tensor([[0, 0, 0, 2, 2], [0, 0, 0, 1, 0], [1, 255, 1, 1, 1]])
        logits = policy(states)
        self.assertEqual(logits.shape, (3, 2))
        # A future answer accidentally passed on turn zero must be invisible.
        torch.testing.assert_close(logits[0], logits[1])
        torch.testing.assert_close(logits, policy.eval()(states))
        nn.functional.cross_entropy(logits, torch.tensor([0, 0, 1])).backward()
        for p in policy.parameters():
            self.assertTrue(torch.isfinite(p.grad).all())

    def test_rounding_is_per_row_and_leaves_bias_intact(self):
        layer = nn.Linear(3, 3)
        weights = torch.tensor([[7., -2.8, .2], [.7, -.28, .02], [0., 0., 0.]])
        with torch.no_grad():
            layer.weight.copy_(weights)
        before = layer.bias.clone()
        self.assertIs(quantize_(layer, 0), layer)
        torch.testing.assert_close(layer.weight, weights)
        quantize_(layer, 4)
        torch.testing.assert_close(layer.weight, torch.tensor(
            [[7., -3., 0.], [.7, -.3, 0.], [0., 0., 0.]]
        ))
        torch.testing.assert_close(layer.bias, before)
        with self.assertRaises(ValueError):
            quantize_(layer, 3)

    def test_snapshot_reload_undoes_rounding(self):
        policy = make_policy()
        actor = make_policy()
        actor.load_state_dict(policy.state_dict())
        quantize_(actor, 8)
        self.assertFalse(torch.equal(policy.qkv.weight, actor.qkv.weight))
        actor.load_state_dict(policy.state_dict())
        states = torch.tensor([[0, 98, 1, 0, 1]])
        torch.testing.assert_close(actor(states), policy(states), atol=0, rtol=0)

    @unittest.skipUnless(importlib.util.find_spec("transformers"), "optional transformers")
    def test_local_language_model_uses_last_unpadded_logits(self):
        from tokenizers import Tokenizer, pre_tokenizers, models
        from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

        vocab = {"?": 0, "A": 1, "B": 2, "Reply": 3, ":": 4}
        tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="?"))
        tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        config = GPT2Config(vocab_size=5, n_embd=8, n_layer=1, n_head=1)
        with tempfile.TemporaryDirectory() as root:
            PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="?").save_pretrained(root)
            GPT2LMHeadModel(config).save_pretrained(root, safe_serialization=True)
            policy = make_policy(root).train()
        self.assertEqual(policy.choices, [1, 2])
        states = torch.tensor([[0, 13, 0, 2, 2], [1, 104, 1, 1, 1]])
        logits = policy(states)
        torch.testing.assert_close(logits, torch.cat([policy(row[None]) for row in states]))
        self.assertFalse(policy.lm.training)
        logits.sum().backward()
        self.assertGreater(policy.lm.get_input_embeddings().weight.grad.abs().sum().item(), 0)
