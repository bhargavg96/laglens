"""Version-pinned actor snapshots. Real-time collection and controlled replay."""

from concurrent.futures import ThreadPoolExecutor
import copy
from queue import Queue
from time import perf_counter

from .policy import quantize_
from .schedule import Event, slots, synthetic, virtual
from .task import rollout


def collect(model, cfg):
    jobs = synthetic(cfg.seed, cfg.slow, 2 * cfg.groups * cfg.size, cfg.fixed_order)
    if cfg.live:
        yield from live(model, jobs, cfg)
        return

    # In virtual time the two decisions can be sampled together at dispatch.
    # The tensor is withheld until its due time. One actor suffices for replay.
    actor = copy.deepcopy(model).to(cfg.actor_device).eval().requires_grad_(False)
    published = None

    def launch(job, version):
        nonlocal published
        if version != published:
            actor.load_state_dict(model.state_dict())
            quantize_(actor, cfg.bits)
            published = version
        return rollout(actor, job, cfg)

    yield from virtual(jobs, cfg.mode, cfg.workers, cfg.cap, 1.0, launch)


def live(model, jobs, cfg):
    """The learner runs on the caller thread while actors sample and wait.

    Never hand mutable training weights to a worker. Each outstanding job
    owns its snapshot. The work bound covers both queued and running jobs.
    """
    limit = slots(cfg.mode, cfg.workers, cfg.cap)
    done = Queue()
    pending = {}
    start = perf_counter()
    step = 0

    def now():
        return (perf_counter() - start) * 1000

    def work(actor, job):
        batch = rollout(actor, job, cfg, delay=cfg.tick_ms * job.duration_ms / 1000)
        return now(), batch

    with ThreadPoolExecutor(max_workers=limit) as pool:
        try:
            while True:
                while len(pending) < limit:
                    job = next(jobs)
                    t0 = now()
                    actor = copy.deepcopy(model).to(cfg.actor_device).eval().requires_grad_(False)
                    quantize_(actor, cfg.bits)
                    future = pool.submit(work, actor, job)
                    pending[future] = (job, step, t0)
                    if cfg.mode != "ordered":
                        future.add_done_callback(done.put)
                future = next(iter(pending)) if cfg.mode == "ordered" else done.get()
                job, version, t0 = pending.pop(future)
                ready, batch = future.result()
                event = Event(job, version, t0, ready, now(), step)
                take = cfg.mode != "cutoff" or event.lag <= cfg.cap
                yield event, take, batch
                step += int(take)
        finally:
            # Count tail work only if every dispatched job actually completed.
            for remaining in pending:
                remaining.result()
