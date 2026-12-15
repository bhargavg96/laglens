"""One real policy-optimization run, with optional torchrun learners."""

import argparse
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import platform
from time import perf_counter

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from .engine import collect
from .policy import make_policy
from .schedule import MODES, slots
from .task import evaluate, objective


@dataclass(frozen=True)
class Config:
    mode: str = "cutoff"
    slow: str = "B"
    workers: int = 6
    cap: int = 3
    steps: int = 150
    seed: int = 11
    groups: int = 4
    size: int = 8
    model: str = "tiny"
    lr: float = 0.001
    clip: float = 0.2
    bits: int = 0
    eval_tickets: int = 64
    device: str = "cpu"
    actor_device: str = "cpu"
    live: bool = False
    tick_ms: float = 5.0
    fixed_order: bool = False
    bf16: bool = False

    def validate(self, world):
        slots(self.mode, self.workers, self.cap)
        if self.slow not in ("A", "B", "equal") or self.bits not in (0, 4, 8):
            raise ValueError("Invalid lane or precision")
        if self.steps < 1 or self.size < 2 or self.groups < 1 or self.seed < 0:
            raise ValueError("Use positive steps and groups, size >= 2, seed >= 0")
        if not 1 <= self.eval_tickets <= 64 or self.groups * self.size % world:
            raise ValueError("Use 1..64 eval tickets and a batch divisible by WORLD_SIZE")
        if not (0 < self.clip < 1 and 0 < self.lr < math.inf and 0 < self.tick_ms < math.inf):
            raise ValueError("Check ratio clip, learning rate or tick duration")
        if self.bf16 and self.device != "cuda":
            raise ValueError("The BF16 learner requires CUDA")
        if self.model != "tiny" and self.lr >= 0.001:
            raise ValueError("Specify a smaller --lr for full-parameter LM training")


def fingerprint():
    digest = sha256()
    for f in sorted(Path(__file__).parent.glob("*.py")):
        if f.stem in {"local", "serve", "adapter", "scale"}:
            continue
        digest.update(f.name.encode() + b"\0" + f.read_bytes())
    return digest.hexdigest()


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def train(cfg, out, *, progress=True, save_weights=False):
    rank, world = (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)
    cfg.validate(world)
    device = torch.device(cfg.device)
    torch.manual_seed(cfg.seed)
    raw = make_policy(cfg.model).to(device)
    if world > 1:
        ids = [torch.cuda.current_device()] if device.type == "cuda" else None
        model = DistributedDataParallel(raw, device_ids=ids)
    else:
        model = raw
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=0.01)
    kept, dropped = dict(A=0, B=0), dict(A=0, B=0)
    ratios, lags, ties, norms, clipped = [], [], [], [], []
    rows = cfg.groups * cfg.size
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        if (out / "summary.json").exists():
            raise FileExistsError(f"Completed run at {out}. Use a new output path.")
        manifest = dict(config=asdict(cfg), source_sha256=fingerprint(), world=world,
                        torch=str(torch.__version__), python=platform.python_version(),
                        machine=platform.machine(), threads=torch.get_num_threads(),
                        parameters=sum(p.numel() for p in raw.parameters()))
        write_json(out / "manifest.json", manifest)
        initial = evaluate(raw, cfg.eval_tickets)
        trace = (out / "trace.jsonl").open("w")
        stream = collect(raw, cfg)
        start = perf_counter()
    try:
        for i in range(cfg.steps):
            if rank == 0:
                while True:
                    event, take, data = next(stream)
                    assert event.step == i
                    lane = event.job.lane
                    (kept if take else dropped)[lane] += 1
                    entry = {**asdict(event), "lag": event.lag, "accepted": take,
                             "attempts": data.tolist()}
                    if take:
                        lags.append(event.lag)
                        break
                    print(json.dumps(entry, allow_nan=False), file=trace)
                batch = data.to(device)
            else:
                batch = torch.empty((rows, 8), device=device)
            if world > 1:
                dist.broadcast(batch, src=0)
            optimizer.zero_grad(set_to_none=True)
            loss, ratio, tied = objective(model, batch, cfg.size, cfg.clip, rank, world, cfg.bf16)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            if world > 1:
                gathered = [torch.empty_like(ratio.contiguous()) for _ in range(world)]
                dist.all_gather(gathered, ratio.contiguous())
                ratio = torch.cat(gathered)
            if rank == 0:
                r = ratio.cpu()
                rewards = data[:, 7].view(-1, cfg.size)
                sign = (rewards - rewards.mean(1, keepdim=True)).reshape(-1, 1)
                flat = ((r > 1 + cfg.clip) & (sign > 0)) | ((r < 1 - cfg.clip) & (sign < 0))
                clipped.append(flat.float().mean().item())
                ratios.append(r.flatten())
                ties.append(tied.item())
                norms.append(norm.item())
                entry.update(grad_norm=norms[-1], clipped_fraction=clipped[-1], tied_fraction=ties[-1],
                             ratios=ratios[-1].tolist())
                print(json.dumps(entry, allow_nan=False), file=trace)
                if (i + 1) % 25 == 0:
                    trace.flush()
                    if progress:
                        print(f"{i + 1}/{cfg.steps} admitted {kept} discarded {dropped}", flush=True)
    finally:
        if rank == 0:
            elapsed = perf_counter() - start
            trace.close()
            stream.close()
            drained = perf_counter() - start
    if rank != 0:
        return
    all_ratios = torch.cat(ratios)
    pending = slots(cfg.mode, cfg.workers, cfg.cap) - 1
    generated = cfg.steps + sum(dropped.values()) + pending
    summary = dict(**manifest, initial=initial, final=evaluate(raw, cfg.eval_tickets),
                   kept=kept, dropped=dropped, pending=pending, generated_tokens=2 * rows * generated,
                   lag_mean=sum(lags) / len(lags), lag_max=max(lags),
                   virtual_ticks=None if cfg.live else event.pulled + 1,
                   train_seconds=elapsed, drained_seconds=drained,
                   clipped_fraction=sum(clipped) / len(clipped), tied_fraction=sum(ties) / len(ties),
                   grad_norm_max=max(norms), ratio_p99=all_ratios.quantile(0.99).item(),
                   ratio_outside=((all_ratios < 1 - cfg.clip) | (all_ratios > 1 + cfg.clip)).float().mean().item())
    if save_weights:
        torch.save(raw.state_dict(), out / "final.pt")
    write_json(out / "summary.json", summary)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--save-weights", action="store_true")
    p.add_argument("--threads", type=int, default=1)
    choices = dict(mode=MODES, slow=("A", "B", "equal"), bits=(0, 4, 8), device=("cpu", "cuda"))
    for name, value in asdict(Config()).items():
        options = dict(action="store_true") if type(value) is bool else dict(
            type=type(value), default=value, choices=choices.get(name))
        p.add_argument("--" + name.replace("_", "-"), **options)
    args = vars(p.parse_args())
    out, save = args.pop("out"), args.pop("save_weights")
    torch.set_num_threads(args.pop("threads"))
    cfg = Config(**args)
    if cfg.device == "cuda":
        torch.cuda.set_device(int(os.getenv("LOCAL_RANK", 0)))
    if int(os.getenv("WORLD_SIZE", 1)) > 1:
        dist.init_process_group("nccl" if cfg.device == "cuda" else "gloo")
    try:
        report = train(cfg, out, save_weights=save)
        if report:
            print(json.dumps(report, indent=2))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
