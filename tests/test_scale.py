"""Exercise the single-device study on CPU with a temporary Drive replacement."""

from contextlib import redirect_stdout
import io
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import torch

from laglens import scale


class ScaleTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())

    def invoke(self, out, stage, *flags):
        # The native CPU backend cannot restore a process-wide thread limit.
        with patch.object(torch, "set_num_threads"), redirect_stdout(io.StringIO()) as log:
            scale.main(["--out", str(out), "--stage", stage, "--device", "cpu",
                        "--model", "tiny", "--seeds", "11", "--steps", "6",
                        "--groups", "2", "--size", "4", "--rank", "2",
                        "--eval-tickets", "2", "--checkpoint-every", "2", *flags])
        return log.getvalue()

    def test_resume_with_pending_rollouts_and_damaged_newest_slot(self):
        clean, resumed, fallback = (self.root / n for n in ("clean", "resumed", "fallback"))
        self.invoke(clean, "pilot")
        shutil.copytree(clean, resumed)
        self.invoke(clean, "train")
        save = scale.save

        def interrupt(folder, state):
            save(folder, state)
            if state["step"] == 4:
                self.assertEqual(len(state["pending"]), 5)
                raise InterruptedError

        with patch.object(scale, "save", interrupt), self.assertRaises(InterruptedError):
            self.invoke(resumed, "train")
        shutil.copytree(resumed, fallback)
        arm = "cutoff-A-11"
        (fallback / arm / "slot-0.pt").write_bytes(b"interrupted copy")
        for out, step in ((resumed, 4), (fallback, 2)):
            with self.subTest(step=step):
                log = self.invoke(out, "train", "--checkpoint-every", "3")
                self.assertIn(f"{arm} step {step}/6, 5 in flight", log)
                for filename in ("history.json", "predictions.json"):
                    self.assertEqual((out / arm / filename).read_bytes(),
                                     (clean / arm / filename).read_bytes())

    def test_identity_completeness_reuse_and_analysis(self):
        out = self.root / "study"
        self.invoke(out, "pilot")
        self.assertEqual(scale.read(out / "pilot.json")["arms_per_seed"], 6)
        with self.assertRaisesRegex(ValueError, "identity mismatch.*study"):
            self.invoke(out, "train", "--study", "ablation")
        with self.assertRaisesRegex(ValueError, "identity mismatch.*rank"):
            self.invoke(out, "train", "--rank", "3")
        self.invoke(out, "train")
        with patch.object(scale, "execute", side_effect=AssertionError("unexpected training")):
            self.assertEqual(self.invoke(out, "train").count("Reused "), 6)
        last = out / "ordered-B-11" / "summary.json"
        hidden = last.rename(last.with_suffix(".hidden"))
        with self.assertRaisesRegex(ValueError, "Missing ordered-B-11"):
            self.invoke(out, "report")
        self.assertFalse((out / "evidence.zip").exists())
        hidden.rename(last)
        self.assertIn("EVIDENCE_READY", self.invoke(out, "report"))
        arms = scale.read(out / "comparison.json")["arms"]
        self.assertEqual(len(arms), 6)
        self.assertEqual(arms["ordered-B"]["slow_share"], .5)
        self.assertEqual(arms["cutoff-A"]["paired_delta_vs_cutoff"], [0.0])
        with zipfile.ZipFile(out / "evidence.zip") as bundle:
            self.assertEqual(bundle.read("comparison.json"), (out / "comparison.json").read_bytes())
            self.assertFalse(any(name.endswith(".pt") for name in bundle.namelist()))
        (out / "keep-A-11" / "history.json").write_text("[]")
        with self.assertRaisesRegex(ValueError, "Inconsistent results"):
            self.invoke(out, "report")

    def test_ablation_budget_projection_and_seed_pairing(self):
        out = self.root / "ablation"
        flags = ["--study", "ablation", "--seeds", "11", "13"]
        self.assertIn("WARNING", self.invoke(out, "pilot", *flags, "--budget-hours", "1e-12"))
        pilot = scale.read(out / "pilot.json")
        self.assertEqual(pilot["arms_per_seed"], 14)
        self.assertEqual(pilot["training_runs"], 28)
        self.assertEqual(pilot["optimizer_steps"], 28 * 6)
        self.assertEqual(len(pilot["seconds_by_operation"]["rescoring"]), 4)
        for active, total in zip(pilot["estimated_active_minutes"], pilot["estimated_serial_minutes"]):
            self.assertGreater(total, active)
        self.assertIn("TRAINING_COMPLETE", self.invoke(out, "train", *flags, "--budget-hours", "1e-12"))
        self.assertEqual(self.invoke(out, "train", *flags).count("Reused "), 28)
        self.invoke(out, "report", *flags)
        report = scale.read(out / "comparison.json")
        self.assertEqual(report["seeds"], [11, 13])
        arms = report["arms"]
        self.assertEqual(set(arms), set(pilot["projection_by_arm"]))
        self.assertIsNone(arms["equal-fixed"]["slow_share"])
        self.assertEqual(arms["equal-fixed"]["control"], "equal-random")
        self.assertEqual(arms["uncorrected-B"]["control"], "keep-B")
        self.assertEqual(arms["cutoff4-A"]["control"], "cutoff-A")
        for label, costs in pilot["projection_by_arm"].items():
            rows = [scale.read(out / f"{label}-{seed}" / "summary.json") for seed in report["seeds"]]
            jobs = sum(r["step"] + r["pending"] + r["dropped"] for r in rows)
            self.assertEqual(jobs, costs["jobs"])
            for r in rows:
                self.assertEqual(r["step"], 6)
                self.assertEqual(r["fixed_order"], label == "equal-fixed")
                self.assertEqual(r["corrected"], not label.startswith("uncorrected-"))
                if label.startswith("sync-"):
                    self.assertEqual((r["workers"], r["lag_max"]), (1, 0))
                if label.startswith(("cutoff4-", "ordered-")):
                    self.assertEqual(r["workers"], 4)
        paired = report["paired"]["ordered"]
        expected = [(a + b) / 2 for a, b in zip(arms["ordered-A"]["paired_delta_vs_cutoff"],
                                               arms["ordered-B"]["paired_delta_vs_cutoff"])]
        self.assertEqual(paired["balanced_delta_by_seed"], expected)
        self.assertEqual(paired["mean_balanced_delta"], sum(expected) / 2)
        self.assertEqual(paired["A_fast_minus_slow"], [0, 0])
        self.assertEqual(paired["B_fast_minus_slow"], [0, 0])
        self.assertEqual(paired["delay_penalty"]["bootstrap95"], [0, 0])
        self.assertEqual(report["cutoff_minus_ordered_penalty"],
                         report["paired"]["cutoff"]["delay_penalty"])

    def test_uncorrected_gradient_is_the_sampled_score(self):
        policy = scale.TinyPolicy().eval()
        batch = torch.tensor([[0, 27, 0, 0, 0, -3., -2., 1],
                              [0, 27, 1, 1, 0, -4., -5., 0]])
        detached = scale.current_logps(policy, batch)
        self.assertFalse(detached.requires_grad)
        batch[:, 5:7] = detached
        loss, ratios, _ = scale.objective(policy, batch, 2, .2, 0, 1, False)
        torch.testing.assert_close(ratios, torch.ones_like(ratios))
        grad = torch.autograd.grad(loss, policy.qkv.weight)[0]
        states = torch.tensor([[0, 27, 0, 2, 2], [0, 27, 0, 2, 2],
                               [0, 27, 1, 0, 0], [0, 27, 1, 1, 1]])
        logps = policy(states).log_softmax(-1)[torch.arange(4), [0, 1, 0, 0]]
        score_loss = -(logps[0] - logps[1] + logps[2] - logps[3]) / 4
        reference = torch.autograd.grad(score_loss, policy.qkv.weight)[0]
        self.assertGreater(reference.norm().item(), 0)
        torch.testing.assert_close(grad, reference)
