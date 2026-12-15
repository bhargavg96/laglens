"""Clock-only sensitivity. Run from the repository root with python -m tools.sweep."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from statistics import mean

from laglens.schedule import synthetic, virtual


def simulate(seed, cap, delay):
    jobs = (replace(j, duration_ms=j.duration_ms - 13 + delay) if j.lane == "B" else j
            for j in synthetic(seed, "B", 64))
    clock = virtual(jobs, "cutoff", 6, cap, 1, lambda *_: None)
    slow, rejected = 0, 0
    for e, take, _ in clock:
        rejected += not take
        slow += take and e.job.lane == "B"
        if e.step == 149 and take:
            return slow, rejected, e.pulled + 1


def sweep():
    data = []
    for cap in range(11):
        for delay in range(1, 14):
            rows = [simulate(seed, cap, delay) for seed in range(11, 19)]
            slow, rejected, ticks = map(mean, zip(*rows))
            data.append(dict(cap=cap, delay=delay, b_jobs=slow, dropped=rejected,
                             ticks=round(ticks, 3)))
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.parse_args().out.write_text(json.dumps(sweep(), indent=1) + "\n")
