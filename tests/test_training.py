"""Small checks of admission, the policy objective and run artifacts."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from laglens import schedule, task
from laglens.schedule import Job
from laglens.train import Config, train


class ScheduleTests(unittest.TestCase):
    jobs = [Job(i, "AB"[i % 2], ms, i + 1) for i, ms in enumerate((7, 1, 2, 3, 1, 4))]

    def test_age_counts_admissions_only_and_includes_the_cap(self):
        launches = []

        def launch(job, version):
            launches.append(job.id)
            return (job.id, version)

        rows = list(schedule.virtual(self.jobs, "cutoff", 3, 1, 1, launch))
        self.assertEqual(launches, list(range(len(self.jobs))))
        self.assertEqual([(e.job.id, e.lag, take) for e, take, _ in rows], [
            (1, 0, True), (2, 1, True), (4, 0, True),
            (3, 2, False), (0, 3, False), (5, 0, True),
        ])
        for e, _, payload in rows:
            self.assertEqual(payload, (e.job.id, e.version))
            self.assertGreaterEqual(e.pulled, e.ready)
        report = schedule.audit(self.jobs, "cutoff", 3, 1, 1)
        self.assertEqual(report["admitted"], {"A": 2, "B": 2})
        self.assertEqual(report["dropped"], 2)
        self.assertEqual(report["admitted_tokens"], 16)
        self.assertEqual(report["virtual_ms"], 10)

    def test_order_and_sync(self):
        for cap in (0, 1, 3):
            rows = schedule.virtual(self.jobs, "ordered", 6, cap, 1, lambda *_: None)
            events = [e for e, take, _ in rows if take]
            self.assertEqual([e.job for e in events], self.jobs)
            self.assertEqual(max(e.lag for e in events), cap)
        sync = schedule.audit(self.jobs, "sync", 6, 3, 1)
        self.assertEqual(sync["max_admitted_lag"], 0)
        self.assertEqual(sync["virtual_ms"], sum(j.duration_ms + 1 for j in self.jobs))

    def test_invalid_measured_trace(self):
        a, b = (vars(j) for j in self.jobs[:2])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.jsonl"
            for rows in ([], [a], [a, a], [a, dict(b, lane="A")],
                         [a, dict(b, duration_ms=float("nan"))], [a, dict(b, tokens=-1)]):
                with self.subTest(rows=rows), self.assertRaises(ValueError):
                    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
                    schedule.load_trace(path)


class TablePolicy(torch.nn.Module):
    """Choose A with probability .75, then copy the observed bit with probability .8."""

    def __init__(self):
        super().__init__()
        self.logits = torch.nn.Parameter(torch.tensor([[.75, .25], [.8, .2], [.2, .8]]).log())
        self.tickets = set()

    def forward(self, x):
        self.tickets.update(x[:, 1].tolist())
        return self.logits[torch.where(x[:, 2] == 0, 0, 1 + x[:, 4])]


class LearningTests(unittest.TestCase):
    def test_both_actions_must_be_correct(self):
        for lane in (0, 1):
            for bit in (0, 1):
                first = torch.tensor([0, 0, 1, 1])
                second = torch.tensor([0, 1, 0, 1])
                reward = task.verify(lane, first, bit, second)
                reply = bit if lane == 0 else 1 - bit
                self.assertEqual(reward.nonzero().flatten().tolist(), [2 * lane + reply])

    def test_behavior_log_probs_observations_and_order_independence(self):
        model = TablePolicy()
        cfg = Config(seed=27, groups=3, size=4)
        job = Job(0, "B", 1, 24)
        batch = task.rollout(model, job, cfg)
        torch.testing.assert_close(batch, task.rollout(model, Job(1, "B", 1, 24), cfg))
        lane, ticket, observed, first, second = batch[:, :5].long().T
        _, tickets, bits = task.prompts(Job(1, "A", 1, 24), cfg.seed, cfg.groups, cfg.size)
        torch.testing.assert_close(ticket, tickets)
        self.assertTrue((ticket < 192).all())
        torch.testing.assert_close(observed, torch.where(first == lane, bits, 1 - bits))
        torch.testing.assert_close(batch[:, 5].exp(), torch.where(first == 0, .75, .25))
        torch.testing.assert_close(batch[:, 6].exp(), torch.where(second == observed, .8, .2))
        torch.testing.assert_close(batch[:, 7], task.verify(lane, first, observed, second))

    def test_exact_held_out_success(self):
        model = TablePolicy()
        scores = task.evaluate(model, 64)
        self.assertEqual(model.tickets, set(range(192, 256)))
        self.assertAlmostEqual(scores["A"], .75 * .8, places=6)
        self.assertAlmostEqual(scores["B"], .25 * .2, places=6)
        self.assertAlmostEqual(scores["balanced"], .325, places=6)
        self.assertAlmostEqual(scores["weaker"], .05, places=6)

    def test_clipping_and_zero_variance(self):
        model = TablePolicy()
        batch = torch.tensor([[0, 3, 0, 0, 0, .5, .8, 1],
                              [0, 3, 1, 1, 1, .5, .8, 0]])
        batch[:, 5:7] = batch[:, 5:7].log()
        loss, ratios, _ = task.objective(model, batch, 2, .2, 0, 1, False)
        torch.testing.assert_close(ratios, torch.tensor([[1.5, 1.], [.5, 1.]]))
        self.assertAlmostEqual(loss.item(), -(1.2 + 1 - .8 - 1) / 4, places=6)
        # Clipping blocks the tool gradient, while the replies can still learn.
        grad = torch.autograd.grad(loss, model.logits)[0]
        self.assertEqual(grad[0].abs().sum().item(), 0)
        self.assertGreater(grad[1:].abs().sum().item(), 0)
        batch[:, 7] = 0
        loss, _, ties = task.objective(model, batch, 2, .2, 0, 1, False)
        self.assertEqual((loss.item(), ties.item()), (0, 1))
        self.assertEqual(torch.autograd.grad(loss, model.logits)[0].abs().sum().item(), 0)

    def test_prompt_split_across_ranks_has_the_same_mean_gradient(self):
        # The first rank sees only successes, the second only failures.
        # Normalizing after sharding would silently zero both gradients.
        model = TablePolicy()
        batch = torch.tensor([[0, 3, 0, 0, 0, .75, .8, 1]] * 2 +
                             [[0, 3, 1, 1, 1, .25, .8, 0]] * 2)
        batch[:, 5:7] = batch[:, 5:7].log()

        def gradient(rank, world):
            loss, ratios, ties = task.objective(model, batch, 4, .2, rank, world, False)
            torch.testing.assert_close(ratios, torch.ones_like(ratios))
            self.assertEqual(ties.item(), 0)
            return torch.autograd.grad(loss, model.logits)[0]

        reference = gradient(0, 1)
        self.assertGreater(reference.abs().sum().item(), 0)
        torch.testing.assert_close((gradient(0, 2) + gradient(1, 2)) / 2, reference)
        with self.assertRaises(ValueError):
            Config(groups=1, size=3).validate(2)

    def test_live_and_virtual_run_accounting(self):
        for live in (False, True):
            with self.subTest(live=live), tempfile.TemporaryDirectory() as directory:
                out = Path(directory)
                cfg = Config(seed=27, live=live, steps=4, groups=2, size=4,
                             workers=3, cap=1, tick_ms=.1, eval_tickets=2)
                report = train(cfg, out, progress=False)
                self.assertEqual(report, json.loads((out / "summary.json").read_text()))
                trace = [json.loads(line) for line in (out / "trace.jsonl").read_text().splitlines()]
                self.assertEqual([r["step"] for r in trace if r["accepted"]], list(range(cfg.steps)))
                self.assertEqual(sum(report["dropped"].values()), len(trace) - cfg.steps)
                self.assertEqual(report["pending"], cfg.workers - 1)
                self.assertEqual(report["generated_tokens"],
                                 (len(trace) + report["pending"]) * cfg.groups * cfg.size * 2)
                self.assertLessEqual(report["lag_max"], cfg.cap)
                self.assertLessEqual(report["clipped_fraction"], report["ratio_outside"])
                self.assertGreaterEqual(report["drained_seconds"], report["train_seconds"])
                self.assertEqual(report["virtual_ticks"] is None, live)
                with self.assertRaises(FileExistsError):
                    train(cfg, out, progress=False)

    def test_actor_failure_does_not_publish_success(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            with patch("laglens.engine.rollout", side_effect=RuntimeError("actor failed")):
                with self.assertRaisesRegex(RuntimeError, "actor failed"):
                    train(Config(seed=27, live=True, steps=1, workers=2), out, progress=False)
            self.assertFalse((out / "summary.json").exists())
