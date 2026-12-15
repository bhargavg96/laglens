"""Exercise both v3 training paths and recovery with small offline fixtures."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import torch

from laglens import scale
from laglens.policy import _prompt
from large import features, study


class LargeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())

    def call(self, name, stage, kind="head", *extra):
        opts = ["--kind", kind, "--model", "35B" if kind == "head" else "4B",
                "--out", str(self.root / name), "--steps", "5", "--stage", stage,
                "--seeds", "11", "--checkpoint-every", "2", "--smoke", *extra]
        with patch.object(torch, "set_num_threads"), redirect_stdout(StringIO()) as stream:
            study.main(opts)
        return stream.getvalue()

    def test_enumeration_no_leakage_and_gradient(self):
        scorer = study.SyntheticScorer()
        states = list(features.histories(0))
        table = torch.stack([scorer.score(_prompt(*s))[0] for s in states])[None]
        model = features.ResidualHead(table, 8)
        actual = model(torch.tensor(states))
        torch.testing.assert_close(actual, table[0, :, :2], atol=0, rtol=0)
        self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), 8208)
        first = torch.tensor([[0, 0, 0, 2, 2], [0, 0, 0, 0, 0]])
        x, y = model(first)
        torch.testing.assert_close(x, y)
        actual[:, 0].sum().backward()
        self.assertGreater(model.delta.B.grad.abs().sum().item(), 0)
        self.assertIsNone(model.delta.base.weight.grad)

    def test_partial_preparation_identity_and_archive(self):
        scorer = study.SyntheticScorer
        calls = 0

        class Interrupted(scorer):
            def score(self, prompt):
                nonlocal calls
                calls += 1
                if calls == 112:
                    raise InterruptedError
                return super().score(prompt)

        with patch.object(study, "SyntheticScorer", Interrupted), self.assertRaises(InterruptedError):
            self.call("one", "pilot")
        first = self.root / "one" / "features" / "part-000.pt"
        before = first.stat().st_mtime_ns
        self.assertIn("PILOT_READY", self.call("one", "pilot"))
        self.assertEqual(before, first.stat().st_mtime_ns)
        with self.assertRaisesRegex(ValueError, "Plan mismatch"):
            self.call("one", "train", "head", "--steps", "6")
        with self.assertRaisesRegex(ValueError, "Cache incomplete"):
            self.call("one", "train", "head", "--cache-only")
        self.assertIn("TRAINING_COMPLETE", self.call("one", "train"))
        self.assertIn("all arms reused", self.call("one", "train"))
        cache = scale.read(self.root / "one" / "cache.json")
        self.assertEqual(sorted(t for m in cache["blocks"] for t in m["tickets"]), list(range(208)))
        first.write_bytes(b"truncated")
        with self.assertRaisesRegex(ValueError, "Invalid or mismatched"):
            features.read_block(first.with_suffix(""), cache["blocks"][0]["tickets"], cache["key"])
        self.assertIn("EVIDENCE_READY", self.call("one", "report"))
        with zipfile.ZipFile(self.root / "one" / "evidence.zip") as z:
            self.assertIn("cache.json", z.namelist())
            self.assertIn("diagnostics.json", z.namelist())
            self.assertFalse(any(n.endswith(".pt") for n in z.namelist()))

    def test_reset_and_resume(self):
        self.call("clean", "pilot", "qlora")
        shutil.copytree(self.root/"clean", self.root/"resumed")
        self.call("clean", "train", "qlora")
        save = scale.save

        def interrupt(folder, state):
            save(folder, state)
            if state["step"] == 2:
                raise InterruptedError

        with patch.object(scale, "save", interrupt), self.assertRaises(InterruptedError):
            self.call("resumed", "train", "qlora")
        self.assertIn("step 2/5", self.call("resumed", "train", "qlora"))
        initial = None
        for p in (self.root/"clean").glob("*-11/predictions.json"):
            self.assertEqual(p.read_bytes(), (self.root/"resumed"/p.parent.name/p.name).read_bytes())
            before = scale.read(p)["before"]
            if initial is not None:
                self.assertEqual(before, initial)
            initial = before
        self.assertIsNotNone(initial)


if __name__ == "__main__":
    unittest.main()
