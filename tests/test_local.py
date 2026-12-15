"""Exercise the local batch worker without a listening socket or model files."""

import unittest
from concurrent.futures import Future
from queue import Queue
from types import SimpleNamespace

import torch

from laglens.local import LocalServer, generate, prepare


class Tokenizer:
    eos_token_id = 4

    def __call__(self, prompts, **kwargs):
        return {"input_ids": [[1 if c == "a" else 2 for c in text] for text in prompts]}

    def decode(self, ids, **kwargs):
        return "".join(["", "a", "b", "\n", ""][i] for i in ids)


class Decoder:
    config = SimpleNamespace(model_type="llama")
    generation_config = SimpleNamespace(eos_token_id=4)

    def __init__(self):
        self.calls = []

    def model(self, **kwargs):
        self.calls.append(kwargs)
        x = kwargs["input_ids"]
        scores = torch.full((len(x), 1, 5), -torch.inf)
        for i, last in enumerate(x[:, -1]):
            if kwargs["past_key_values"] is not None:
                scores[i, 0, 3] = 0  # newline on the second token
            elif last == 2:
                scores[i, 0, 4] = 0  # EOS on the first token
            else:
                scores[i, 0, 1:3] = 0
        return SimpleNamespace(last_hidden_state=scores, past_key_values="cached")

    def lm_head(self, hidden):
        return hidden


class LocalTests(unittest.TestCase):
    def test_coalesce_requests_and_exclude_invalid_rows(self):
        worker = SimpleNamespace(pending=Queue())
        first, bad, second = Future(), Future(), Future()
        for prompts, n, limit, future in [("a", 2, 12, first), ("abc", 9, 2, bad),
                                          (["aa", "b"], 1, 1, second)]:
            body = dict(model="local", prompt=prompts, n=n, temperature=0, max_tokens=limit)
            worker.pending.put((body, future))
        worker.pending.put(None)
        model = Decoder()
        LocalServer.run_batches(worker, model, Tokenizer())
        self.assertIsInstance(bad.exception(), ValueError)
        self.assertEqual(first.result()["usage"], dict(prompt_tokens=1, completion_tokens=4,
                                                       total_tokens=5))
        self.assertEqual(first.result()["choices"], [
            dict(index=i, text="a", finish_reason="stop") for i in range(2)
        ])
        self.assertEqual(second.result()["usage"]["prompt_tokens"], 3)
        self.assertEqual(second.result()["choices"], [
            dict(index=0, text="a", finish_reason="length"),
            dict(index=1, text="", finish_reason="stop"),
        ])
        prefill, decode = model.calls
        self.assertEqual(prefill["attention_mask"].tolist(), [[0, 1], [0, 1], [1, 1], [0, 1]])
        self.assertEqual(decode["position_ids"].flatten().tolist(), [1, 1, 2, 1])
        self.assertEqual(decode["past_key_values"], "cached")
        self.assertEqual(decode["input_ids"].shape, (4, 1))

    def test_seed_is_independent_of_neighbors(self):
        tok = Tokenizer()
        req = prepare(dict(model="local", prompt="a", n=4, seed=37), tok, 192)
        other = prepare(dict(model="local", prompt="aaa", n=2, seed=2), tok, 192)
        solo = generate(Decoder(), tok, [req])[0]
        mixed = generate(Decoder(), tok, [other, req])[1]
        self.assertEqual(solo, mixed)

    def test_limits(self):
        base = dict(model="local", prompt="a")
        for override in (dict(prompt="a" * 161), dict(prompt=["a"] * 9), dict(prompt=""),
                         dict(seed=-1), dict(max_tokens=33), dict(temperature=float("nan")),
                         dict(stream=True), dict(stop=["x"]), dict(model="unknown")):
            with self.assertRaises(ValueError):
                prepare({**base, **override}, Tokenizer(), 192)
