"""Collect paired two-turn rollout timings from a vLLM completions endpoint."""

import argparse
import json
import math
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen


def complete(args, prompt, n, seed):
    body = dict(model=args.model, prompt=prompt, n=n, seed=seed,
                max_tokens=12, temperature=0.7, stop=["\n"], stream=False)
    request = Request(args.base_url.rstrip("/") + "/completions",
                      data=json.dumps(body).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=120) as response:
        data = json.load(response)

    choices = sorted(data["choices"], key=lambda c: c["index"])
    if [c["index"] for c in choices] != list(range(args.group_size)):
        raise ValueError("Missing or duplicate choices in completions response")
    if any(c["finish_reason"] not in ("length", "stop") or
           not isinstance(c["text"], str) for c in choices):
        raise ValueError("Invalid completion")
    usage = data["usage"]
    counts = usage["prompt_tokens"], usage["completion_tokens"]
    if any(type(count) is not int or count <= 0 for count in counts):
        raise ValueError("Expected positive integer token counts")
    return choices, counts


def dispatch_lanes(pairs, order_seed, fixed_order):
    """Draw order on the submitter, independently of sampling and worker timing."""
    rng = random.Random(order_seed)
    for _ in range(pairs):
        yield from ("AB" if fixed_order or rng.getrandbits(1) else "BA")


def group(args, index, lane):
    pair = index // 2
    delay = args.delay_b_ms if lane == "B" else args.delay_a_ms
    key = str(1000 + pair)
    value = str(100 + (pair * 157 + 83) % 900)
    prompt = (
        "Find the locker number for the given parcel. Copy the parcel ID "
        "after LOOKUP and the returned number after ANSWER.\n"
        "PARCEL 507\nLOOKUP 507\nRESULT 339\nANSWER 339\n"
        "PARCEL 612\nLOOKUP 612\nRESULT 218\nANSWER 218\n"
        f"PARCEL {key}\nLOOKUP"
    )
    start = time.perf_counter()
    calls, first = complete(args, prompt, args.group_size, 2 * pair)
    valid = [c["finish_reason"] == "stop" and c["text"].strip() == key for c in calls]
    # Even an invalid lookup pays the same latency and takes a second turn.
    time.sleep(delay / 1000)
    followups = [
        f"{prompt} {call['text'].strip()}\nRESULT {value if ok else 'MISS'}\nANSWER"
        for call, ok in zip(calls, valid)
    ]
    answers, second = complete(args, followups, 1, 2 * pair + 1)
    rewards = [int(ok and a["finish_reason"] == "stop" and a["text"].strip() == value)
               for a, ok in zip(answers, valid)]
    return dict(id=index, lane=lane, duration_ms=(time.perf_counter() - start) * 1000,
                tokens=first[1] + second[1], prompt_tokens=first[0] + second[0],
                delay_ms=delay, rewards=rewards, valid_calls=sum(valid),
                parcel=key, locker=value,
                turns=[[dict(text=c["text"], finish_reason=c["finish_reason"]) for c in turn]
                       for turn in (calls, answers)])


def summarize(rows, seconds, fleet_usd_hour):
    tokens = sum(row["tokens"] for row in rows)
    results = dict(wall_s=seconds, tokens=tokens, tokens_per_s=tokens / seconds,
                   prompt_tokens=sum(row["prompt_tokens"] for row in rows),
                   groups_per_s=len(rows) / seconds)
    for lane in "AB":
        subset = [row for row in rows if row["lane"] == lane]
        times = sorted(row["duration_ms"] for row in subset)
        rewards = [r for row in subset for r in row["rewards"]]
        results[lane] = dict(p50_ms=times[math.ceil(len(times) * 0.50) - 1],
                             p95_ms=times[math.ceil(len(times) * 0.95) - 1],
                             accuracy=sum(rewards) / len(rewards))
    if fleet_usd_hour is not None:
        results["usd"] = seconds * fleet_usd_hour / 3600
        results["usd_per_million_generated"] = results["usd"] * 1e6 / tokens
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=16)
    parser.add_argument("--order-seed", type=int, default=11,
                        help="seed for randomizing lane order within pairs (default 11)")
    parser.add_argument("--fixed-order", action="store_true",
                        help="submit A first for every pair, ignoring --order-seed")
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--concurrency", type=int, default=4, help="maximum simultaneous groups")
    parser.add_argument("--delay-a-ms", type=float, default=0)
    parser.add_argument("--delay-b-ms", type=float, default=250)
    parser.add_argument("--fleet-usd-hour", type=float)
    args = parser.parse_args(argv)
    if min(args.pairs, args.group_size, args.concurrency) < 1:
        parser.error("pairs, group size and concurrency must be positive")
    for x in [args.delay_a_ms, args.delay_b_ms, args.fleet_usd_hour]:
        if x is not None and (not math.isfinite(x) or x < 0):
            parser.error("delays and price must be finite and nonnegative")
    if args.out.exists():
        parser.error("output exists, choose a fresh path")
    args.out.parent.mkdir(parents=True, exist_ok=True)

    start = time.perf_counter()
    rows = []
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        lanes = dispatch_lanes(args.pairs, args.order_seed, args.fixed_order)
        jobs = {pool.submit(group, args, i, lane): i for i, lane in enumerate(lanes)}
        for job in as_completed(jobs):
            try:
                rows.append(job.result())
            except Exception as error:
                for other in jobs:
                    other.cancel()
                raise RuntimeError(f"Group {jobs[job]} failed, no trace written") from error
            print(f"Completed {len(rows)}/{len(jobs)} groups", file=sys.stderr)
    summary = summarize(rows, time.perf_counter() - start, args.fleet_usd_hour)
    summary["config"] = {k: v for k, v in vars(args).items() if k not in ("base_url", "out")}
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        trace = Path(tmp) / "trace.jsonl"
        with trace.open("w", encoding="utf-8") as output:
            for row in sorted(rows, key=lambda r: r["id"]):
                output.write(json.dumps(row) + "\n")
        args.out.hardlink_to(trace)  # Atomic, and refuses even a racing overwrite.
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
