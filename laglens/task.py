"""Two turns, constant action length, and an exact success oracle."""

import time
import torch


def verify(lane, first, bit, second):
    return ((first == lane) & (second == (bit ^ lane))).float()


def prompts(job, seed, groups, size):
    # Separate prompt and action streams. Never couple actions to completion order.
    pair = job.id // 2
    rng = torch.Generator().manual_seed(seed * 1_000_003 + pair)
    ticket = torch.randint(192, (groups,), generator=rng).repeat_interleave(size)
    bit = torch.randint(2, (groups,), generator=rng).repeat_interleave(size)
    lane = torch.full_like(ticket, int(job.lane == "B"))
    return lane, ticket, bit


def states(lane, ticket, first=None, bit=None):
    if first is None:
        return torch.stack((lane, ticket, torch.zeros_like(lane),
                            torch.full_like(lane, 2), torch.full_like(lane, 2)), 1)
    return torch.stack((lane, ticket, torch.ones_like(lane), first, bit), 1)


def logp(logits, actions):
    return logits.float().log_softmax(-1).gather(-1, actions[:, None]).squeeze(-1)


@torch.no_grad()
def rollout(actor, job, cfg, delay=0.0):
    device = next(actor.parameters()).device
    lane, ticket, hidden = prompts(job, cfg.seed, cfg.groups, cfg.size)
    key = (job.id // 2) * 2 + int(job.lane == "B")
    rng = torch.Generator().manual_seed(10**12 + cfg.seed * 1_000_003 + key)

    def sample(x):
        logits = actor(x.to(device)).float().cpu()
        action = torch.multinomial(logits.softmax(-1), 1, generator=rng).squeeze(1)
        return action, logp(logits, action)

    first, p0 = sample(states(lane, ticket))
    if delay:
        time.sleep(delay)
    # A wrong lookup returns the other register. It still costs a turn.
    observed = hidden ^ (first != lane).long()
    second, p1 = sample(states(lane, ticket, first, observed))
    reward = verify(lane, first, observed, second)
    # Fixed-width wire format, integers here are exactly representable in FP32.
    return torch.stack((lane, ticket, observed, first, second, p0, p1, reward), 1)


def objective(model, batch, size, clip, rank, world, bf16):
    """Whole-prompt advantages, then rank-local rows with equal token counts."""
    rewards = batch[:, 7].reshape(-1, size)
    centered = rewards - rewards.mean(1, keepdim=True)
    std = rewards.std(1, correction=0, keepdim=True)
    advantage = (centered / std.clamp_min(1e-6)).flatten().chunk(world)[rank]
    shard = batch.chunk(world)[rank]
    lane, ticket, observed, first, second = shard[:, :5].long().T
    x = torch.cat((states(lane, ticket), states(lane, ticket, first, observed)))
    with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=bf16):
        logits = model(x)
    current = logp(logits, torch.cat((first, second))).reshape(2, -1).T
    ratio = (current - shard[:, 5:7]).exp()
    adv = advantage[:, None]
    loss = -torch.minimum(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv).mean()
    return loss, ratio.detach(), (std == 0).float().mean()


@torch.no_grad()
def predictions(model, count):
    """P(correct tool) * P(correct reply | correct tool), no Monte Carlo noise."""
    device = next(model.parameters()).device
    lane, ticket, bit = torch.cartesian_prod(
        torch.arange(2), torch.arange(192, 192 + count), torch.arange(2)
    ).T.to(device)

    def prob(x, target):
        # Bound the memory for vocabulary logits on language models.
        chunks = 16 if hasattr(model, "lm") else 512
        logits = torch.cat([model(a) for a in x.split(chunks)])
        return logp(logits, target).exp()

    tool = prob(states(lane, ticket), lane)
    reply = prob(states(lane, ticket, lane, bit), bit ^ lane)
    return torch.stack([lane, ticket, bit, tool, reply], 1).cpu()


def scores_from(rows):
    scores = (rows[:, 3] * rows[:, 4]).reshape(2, -1).mean(1).tolist()
    return {"A": scores[0], "B": scores[1], "balanced": sum(scores) / 2,
            "weaker": min(scores)}


def evaluate(model, count):
    return scores_from(predictions(model, count))
