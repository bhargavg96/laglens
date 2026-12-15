"""A single consumer and bounded outstanding work, with a virtual clock."""

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random

MODES = ("cutoff", "keep", "ordered", "sync")


@dataclass(frozen=True)
class Job:
    id: int
    lane: str
    duration_ms: float
    tokens: int


@dataclass(frozen=True)
class Event:
    job: Job
    version: int
    start: float
    ready: float
    pulled: float
    step: int

    @property
    def lag(self):
        return self.step - self.version


def slots(mode, workers, cap):
    if mode not in MODES or workers < 1 or cap < 0:
        raise ValueError("Expected a known mode, positive workers and nonnegative cap")
    if mode == "sync":
        return 1
    if mode == "ordered":
        return min(workers, cap + 1)
    return workers


def synthetic(seed, slow, tokens, fixed_order=False):
    order = random.Random(seed + 98765)
    rng = random.Random(seed)
    i = 0
    while True:
        jitter = rng.random() / 2
        for lane in ("AB" if fixed_order or order.getrandbits(1) else "BA"):
            delay = 7 if slow == "equal" else (13 if slow == lane else 1)
            yield Job(i, lane, delay + jitter, tokens)
            i += 1


def virtual(jobs, mode, workers, cap, step_ms, launch):
    """Yield each decision. The caller trains before requesting the next one.

    Slots include waiting results. Refill a consumed slot after publication,
    or immediately on rejection. Resolve simultaneous completions by job ID.
    """
    limit = slots(mode, workers, cap)
    if not math.isfinite(step_ms) or step_ms <= 0:
        raise ValueError("Learner duration must be positive and finite")
    it = iter(jobs)
    now, step = 0.0, 0
    pending = []
    while True:
        while len(pending) < limit:
            job = next(it, None)
            if job is None:
                break
            payload = launch(job, step)
            pending.append((now + job.duration_ms, job.id, job, step, now, payload))
        if not pending:
            return
        ix = 0 if mode == "ordered" else min(range(len(pending)), key=pending.__getitem__)
        ready, _, job, version, start, payload = pending.pop(ix)
        now = max(now, ready)
        event = Event(job, version, start, ready, now, step)
        accepted = mode != "cutoff" or event.lag <= cap
        yield event, accepted, payload
        if accepted:
            now += step_ms
            step += 1


def load_trace(path):
    jobs = []
    for i, line in enumerate(path.read_text().splitlines()):
        row = json.loads(line)
        job = Job(**{k: row[k] for k in ("id", "lane", "duration_ms", "tokens")})
        if (type(job.id) is not int or job.id != i or job.lane not in ("A", "B")
                or (i % 2 and job.lane == jobs[-1].lane)
                or type(job.tokens) is not int or job.tokens < 0
                or type(job.duration_ms) not in (int, float)
                or not math.isfinite(job.duration_ms) or job.duration_ms <= 0):
            raise ValueError(f"Invalid job at line {i + 1}")
        jobs.append(job)
    if not jobs or len(jobs) % 2:
        raise ValueError("Expected complete A/B pairs")
    return jobs


def audit(jobs, mode, workers, cap, step_ms):
    kept = {"A": 0, "B": 0}
    tokens, max_lag, end = 0, 0, 0
    for event, take, _ in virtual(jobs, mode, workers, cap, step_ms, lambda *_: None):
        end = event.pulled + take * step_ms
        if take:
            kept[event.job.lane] += 1
            tokens += event.job.tokens
            max_lag = max(max_lag, event.lag)
    return dict(mode=mode, admitted=kept, dropped=len(jobs) - sum(kept.values()),
                max_admitted_lag=max_lag, virtual_ms=end, admitted_tokens=tokens)


def main():
    p = argparse.ArgumentParser(description="Replay fixed service times against a virtual learner")
    p.add_argument("trace", type=Path)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--cap", type=int, default=3)
    p.add_argument("--step-ms", type=float, required=True)
    args = p.parse_args()
    jobs = load_trace(args.trace)
    for mode in MODES:
        print(json.dumps(audit(jobs, mode, args.workers, args.cap, args.step_ms)))


if __name__ == "__main__":
    main()
