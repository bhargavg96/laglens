"""Reproduce the comparison, resuming only completed, matching runs."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from statistics import mean, stdev

import torch

from .schedule import MODES
from .train import Config, fingerprint, train, write_json


def conditions():
    for slow in ("A", "B"):
        for mode in MODES:
            yield f"{mode}-{slow}", dict(mode=mode, slow=slow)
        yield f"rounded-{slow}", dict(mode="keep", slow=slow, bits=4)
    yield "cutoff-equal", dict(slow="equal")
    yield "fixed-equal", dict(slow="equal", fixed_order=True)
    for slow in ("A", "B"):
        yield f"four-{slow}", dict(slow=slow, workers=4)


def compact(summary):
    row = dict(seed=summary["config"]["seed"], a_jobs=summary["kept"]["A"],
               b_jobs=summary["kept"]["B"], drop_a=summary["dropped"]["A"],
               drop_b=summary["dropped"]["B"], **summary["final"])
    for name in ("pending", "generated_tokens", "lag_mean", "lag_max", "virtual_ticks",
                 "tied_fraction", "clipped_fraction", "grad_norm_max", "ratio_p99", "ratio_outside"):
        row[name] = summary[name]
    return row


def paired(rows, other, metric):
    assert [r["seed"] for r in rows] == [r["seed"] for r in other]
    diffs = [r[metric] - b[metric] for r, b in zip(rows, other)]
    return dict(mean=mean(diffs), sd=stdev(diffs), low=min(diffs), high=max(diffs))


def study(out):
    torch.set_num_threads(1)
    seeds = range(11, 19)
    report = dict(defaults=asdict(Config()), source_sha256=fingerprint(), arms={}, paired={})
    arms = report["arms"]
    for name, overrides in conditions():
        rows = []
        for seed in seeds:
            cfg = Config(seed=seed, **overrides)
            path = out / name / str(seed)
            done = path / "summary.json"
            if done.exists():
                run = json.loads(done.read_text())
                if (run["config"] != asdict(cfg) or run["source_sha256"] != report["source_sha256"]
                        or run["torch"] != str(torch.__version__) or run["world"] != 1):
                    raise ValueError(f"Run mismatch at {path}. Choose a fresh --out.")
            else:
                run = train(cfg, path, progress=False)
            if sum(run["kept"].values()) != cfg.steps:
                raise ValueError(f"Incomplete run at {path}")
            rows.append(compact(run))
        report["environment"] = {k: run[k] for k in ("machine", "python", "torch", "threads", "parameters")}
        avg = {k: mean(row[k] for row in rows) for k in rows[0] if k != "seed"}
        arms[name] = dict(overrides=overrides, mean=avg, rows=rows)
        print(f"{name:14s} {len(rows)} seeds   A jobs {avg['a_jobs']:6.2f}   "
              f"P(A) {avg['A']:.4f}   P(B) {avg['B']:.4f}   "
              f"balanced {avg['balanced']:.4f}   ticks {avg['virtual_ticks']:.1f}", flush=True)
    for lane, other in (("A", "B"), ("B", "A")):
        report["paired"][f"{lane}_fast_minus_slow"] = paired(
            arms[f"cutoff-{other}"]["rows"], arms[f"cutoff-{lane}"]["rows"], lane)
        for mode in ("cutoff", "keep", "ordered", "rounded"):
            report["paired"][f"{mode}-{lane}_minus_sync"] = paired(
                arms[f"{mode}-{lane}"]["rows"], arms[f"sync-{lane}"]["rows"], "balanced")
    write_json(out / "study.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/study"))
    study(parser.parse_args().out)
