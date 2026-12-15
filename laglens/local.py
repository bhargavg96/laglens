"""Loopback CPU completions server for the two-turn laglens.serve probe."""

import argparse
import json
import os
import time
from concurrent.futures import Future
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Thread

import torch


@dataclass
class Request:
    prompts: list[list[int]]
    n: int
    seed: int
    temperature: float
    limit: int


def prepare(body, tokenizer, context):
    if not isinstance(body, dict) or body.get("model") != "local":
        raise ValueError("Expected model 'local'")
    if body.get("stream", False) is not False or body.get("stop", ["\n"]) not in ("\n", ["\n"]):
        raise ValueError("Only non-streaming completions with newline stop are supported")
    prompts = body.get("prompt")
    if isinstance(prompts, str):
        prompts = [prompts]
    n, seed = body.get("n", 1), body.get("seed", 0)
    limit, temp = body.get("max_tokens", 12), body.get("temperature", 0.7)
    if (not isinstance(prompts, list) or not prompts or type(n) is not int
            or n < 1 or len(prompts) * n > 8 or not all(isinstance(p, str) for p in prompts)):
        raise ValueError("Expected strings and 1..8 total choices")
    if (type(limit) is not int or not 1 <= limit <= 32 or type(seed) is not int
            or not 0 <= seed < 2**60 or type(temp) not in (float, int) or not 0 <= temp <= 2):
        raise ValueError("Invalid max_tokens, seed or temperature")
    ids = tokenizer(prompts, add_special_tokens=False)["input_ids"]
    if any(not row or len(row) > context - 32 for row in ids):
        raise ValueError(f"Use nonempty prompts of at most {context - 32} tokens")
    return Request(ids, n, seed, temp, limit)


@torch.inference_mode()
def generate(model, tokenizer, requests):
    """One padded prefill followed by cached decoding. A row owns its sampler."""
    rows = [(r, p, torch.Generator().manual_seed(8 * r.seed + i * r.n + j))
            for r in requests for i, p in enumerate(r.prompts) for j in range(r.n)]
    width = max(len(p) for _, p, _ in rows)
    x = torch.tensor([[0] * (width - len(p)) + p for _, p, _ in rows])
    mask = (torch.arange(width) >= torch.tensor([width - len(p) for _, p, _ in rows])[:, None]).long()
    pos = (mask.cumsum(1) - 1).clamp_min(0)
    cache = None
    generated = [[] for _ in rows]
    choices = [None] * len(rows)
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos, tokenizer.eos_token_id])
    while None in choices:
        kwargs = dict(input_ids=x, attention_mask=mask, position_ids=pos,
                      use_cache=True, past_key_values=cache)
        if model.config.model_type == "llama":
            # Only the final prefill position needs a vocabulary projection.
            out = model.model(**kwargs)
            logits = model.lm_head(out.last_hidden_state[:, -1])
        else:
            out = model(**kwargs)
            logits = out.logits[:, -1]
        cache = out.past_key_values
        next_ids = torch.zeros(len(rows), 1, dtype=torch.long)
        for i, (r, _, rng) in enumerate(rows):
            if choices[i] is not None:
                continue
            scores = logits[i].float()
            if r.temperature:
                probs = ((scores - scores.max()) / r.temperature).softmax(-1)
                token = torch.multinomial(probs, 1, generator=rng).item()
            else:
                token = scores.argmax().item()
            next_ids[i, 0] = token
            generated[i].append(token)
            text = tokenizer.decode(generated[i], skip_special_tokens=True,
                                    clean_up_tokenization_spaces=False)
            stop = token in eos or "\n" in text
            if stop or len(generated[i]) == r.limit:
                choices[i] = dict(text=text.partition("\n")[0], finish_reason="stop" if stop else "length")
        x = next_ids
        pos = pos[:, -1:] + 1
        mask = torch.cat([mask, torch.ones_like(x)], dim=1)

    results, start = [], 0
    for r in requests:
        end = start + len(r.prompts) * r.n
        selected = [dict(index=i, **c) for i, c in enumerate(choices[start:end])]
        prompt = sum(map(len, r.prompts))
        completion = sum(map(len, generated[start:end]))
        results.append(dict(choices=selected, usage=dict(prompt_tokens=prompt,
                            completion_tokens=completion, total_tokens=prompt + completion)))
        start = end
    return results


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, payload):
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/health":
            return self.reply(200, {"status": "ok"})
        self.reply(404, {"error": "Unknown route"})

    def do_POST(self):
        if self.path != "/v1/completions":
            return self.reply(404, {"error": "Unknown route"})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 1 <= size <= 32768:
                return self.reply(413, {"error": "Expected 1..32768 bytes"})
            body = json.loads(self.rfile.read(size))
            future = Future()
            self.server.pending.put_nowait((body, future))
            self.reply(200, future.result(timeout=110))
        except ValueError as exc:
            self.reply(400, {"error": str(exc)})
        except (Full, TimeoutError):
            self.reply(503, {"error": "Server busy"})
        except Exception as exc:
            self.log_error("Generation failed: %s", exc)
            self.reply(500, {"error": "Generation failed"})


class LocalServer(ThreadingHTTPServer):
    def __init__(self, port, model, tokenizer):
        super().__init__(("127.0.0.1", port), Handler)
        self.pending = Queue(maxsize=32)
        self.worker = Thread(target=self.run_batches, args=(model, tokenizer), daemon=True)
        self.worker.start()

    def run_batches(self, model, tokenizer):
        context = min(getattr(model.config, "max_position_embeddings", 192), 192)
        while True:
            first = self.pending.get()
            if first is None:
                return
            jobs = [first]
            deadline = time.monotonic() + 0.002
            while len(jobs) < 4:
                try:
                    job = self.pending.get(timeout=max(0, deadline - time.monotonic()))
                except Empty:
                    break
                if job is None:
                    self.pending.put(None)
                    break
                jobs.append(job)
            valid = []
            for body, future in jobs:
                try:
                    valid.append((prepare(body, tokenizer, context), future))
                except Exception as exc:
                    future.set_exception(exc)
            if valid:
                requests, futures = zip(*valid)
                try:
                    for future, result in zip(futures, generate(model, tokenizer, requests)):
                        future.set_result(result)
                except Exception as exc:
                    for future in futures:
                        future.set_exception(exc)

    def server_close(self):
        if hasattr(self, "worker") and self.worker.is_alive():
            self.pending.put(None)
            self.worker.join()
        super().server_close()


def main():
    os.environ.setdefault("USE_TF", "0")  # Token decoding needs only PyTorch.
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if not args.model.is_dir() or args.threads < 1 or not 1 <= args.port <= 65535:
        parser.error("Supply a local model directory, positive thread count and valid port")
    torch.set_num_threads(args.threads)
    options = dict(local_files_only=True, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(args.model, **options)
    model = AutoModelForCausalLM.from_pretrained(args.model, use_safetensors=True, **options).float().eval()
    with LocalServer(args.port, model, tokenizer) as server:
        print(f"Serving local on http://127.0.0.1:{args.port}/v1", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
