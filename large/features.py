"""Persist exact two-action base logits and a fixed sample of vocabulary logits.

The cache has no actions, rewards or sampled trajectories. A frozen backbone
can be evaluated once per possible history on this finite task.
"""
from time import perf_counter

import torch
from torch import nn

from laglens.adapter import LoRALinear
from laglens.policy import _prompt
from laglens.scale import digest, read
from laglens.schedule import synthetic, virtual
from laglens.task import prompts
from laglens.train import Config, write_json

WIDTH = 1024


def histories(ticket):
    for lane in (0, 1):
        yield lane, ticket, 0, 2, 2
        for action in (0, 1):
            for bit in (0, 1):
                yield lane, ticket, 1, action, bit


def blocks(args):
    """Include all pilot tickets plus the evaluation grid in the first blocks."""
    cfg = Config(seed=7, groups=args.groups, size=args.size)
    tickets = set(range(192, 192 + args.eval_tickets))

    def visit(job, version):
        tickets.update(prompts(job, cfg.seed, cfg.groups, cfg.size)[1].tolist())

    for event, take, _ in virtual(synthetic(cfg.seed, "B", 0, False), "cutoff", 6, 3, 1, visit):
        if take and event.step == 3:
            break
    for pilot, group in [(True, sorted(tickets)), (False, sorted(set(range(192)) - tickets))]:
        for i in range(0, len(group), 8):
            yield pilot, group[i:i+8]


def chunks(args, pilot):
    for i, (required, tickets) in enumerate(blocks(args)):
        if not pilot or required:
            yield args.out / "features" / f"part-{i:03}", tickets


def read_block(path, tickets, key):
    marker = path.with_suffix(".json")
    if not marker.exists():
        return None, None
    meta = read(marker)
    if (meta["key"] != key or meta["tickets"] != tickets
            or digest(path.with_suffix(".pt")) != meta["sha256"]):
        raise ValueError(f"Invalid or mismatched feature shard {path}")
    data = torch.load(path.with_suffix(".pt"), weights_only=True, map_location="cpu")
    if (data.shape != (len(tickets), 10, WIDTH + 2) or data.dtype != torch.float32
            or not torch.isfinite(data).all()):
        raise ValueError(f"Invalid features at {path}")
    return meta, data


def audit(args, key, pilot):
    verified, missing = [], []
    for path, tickets in chunks(args, pilot):
        meta, _ = read_block(path, tickets, key)
        if meta is None:
            missing.extend(tickets)
        else:
            verified.append(meta)
    return verified, missing


def fill(args, key, pilot, scorer, deadline):
    """Only an uncommitted block is repeated after preemption."""
    (args.out / "features").mkdir(exist_ok=True)
    # Check state reset on different lane/turn histories, including a held-out ticket.
    anchors = [_prompt(0, 0, 0, 2, 2), _prompt(1, 192, 1, 1, 0)]
    left, right = [scorer.score(p)[0].clone() for p in anchors]
    for p, before in zip(anchors, (left, right)):
        torch.testing.assert_close(scorer.score(p)[0], before, rtol=1e-4, atol=1e-3)
    print("SCORER_READY • A/B/A check passed", flush=True)
    for path, tickets in chunks(args, pilot):
        if read_block(path, tickets, key)[0] is not None:
            continue
        if perf_counter() >= deadline:
            return False
        start = perf_counter()
        rows, count = [], 0
        for ticket in tickets:
            for state in histories(ticket):
                row, tokens = scorer.score(_prompt(*state))
                rows.append(row)
                count += tokens
        data = torch.stack(rows).reshape(len(tickets), 10, WIDTH + 2)
        if data.dtype != torch.float32 or not torch.isfinite(data).all():
            raise ValueError("Nonfinite or malformed GGUF output")
        tmp, target = path.with_suffix(".partial"), path.with_suffix(".pt")
        torch.save(data, tmp)
        sha = digest(tmp)
        tmp.replace(target)
        if digest(target) != sha:
            raise IOError(f"Failed feature readback {path}")
        # Commit only after a second forward agrees with the persisted last history.
        state = list(histories(tickets[-1]))[-1]
        saved = torch.load(target, map_location="cpu", weights_only=True)
        torch.testing.assert_close(saved[-1, -1], scorer.score(_prompt(*state))[0],
                                   rtol=1e-4, atol=1e-3)
        elapsed = perf_counter() - start
        write_json(path.with_suffix(".json"), dict(
            tickets=tickets, key=key, sha256=sha, prompt_tokens=count, seconds=elapsed,
            gpu_load_mib=getattr(scorer, "gpu_mib", None)))
        print(path.name, len(rows), "histories", round(elapsed, 1), "s",
              round(count / elapsed, 1), "prompt tokens/s including I/O", flush=True)
    return True


def load(args, key, pilot):
    table = torch.full((192 + args.eval_tickets, 10, WIDTH + 2), float("nan"))
    manifest = []
    for path, tickets in chunks(args, pilot):
        meta, data = read_block(path, tickets, key)
        if meta is None:
            raise ValueError(f"Missing features at {path}")
        table[tickets] = data
        manifest.append(meta)
    return table, manifest


class ResidualHead(nn.Module):
    """Low-rank policy update on fixed, per-history normalized logit features."""

    def __init__(self, table, rank):
        super().__init__()
        self.register_buffer("table", table, persistent=False)
        base = nn.Linear(WIDTH, 2, bias=False)
        base.weight.detach().zero_()
        base.requires_grad_(False)
        self.delta = LoRALinear(base, rank)

    def forward(self, states):
        lane, ticket, turn, action, bit = states.T
        offset = 5 * lane + turn * (1 + 2 * action + bit)
        row = self.table[ticket, offset]
        if not torch.isfinite(row).all():
            raise ValueError("History was not prepared")
        x = nn.functional.layer_norm(row[:, 2:], (WIDTH,))
        return row[:, :2] + self.delta(x)
