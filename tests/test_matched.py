"""Offline v4 gates, budget selection, integrity, recovery and evidence."""
import argparse
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from laglens import scale
from large import matched, study
from large.moe_assets import MOE


class MatchedTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        self.root = Path(temp.name)

    def call(self, model, stage, *opts):
        args = ["--model", model, "--run", "test", "--root", str(self.root),
                "--stage", stage, "--smoke", *opts]
        with patch.object(torch, "set_num_threads"), redirect_stdout(StringIO()) as log:
            matched.main(args)
        return log.getvalue()

    def folder(self, model):
        return self.root / matched.BOOKS[model] / "test"

    def test_shard_sizes_and_identity(self):
        self.assertEqual(MOE["20B"]["bytes"], 12525742660)
        self.assertEqual(MOE["35B"]["bytes"], 71903776776)
        for model, spec in MOE.items():
            self.assertEqual(sum(m["bytes"] for m in spec["weights"].values()), spec["bytes"])
            self.assertEqual(study.specification(argparse.Namespace(
                smoke=False, kind="qlora", model=model)), spec)
            self.assertEqual(len(spec["weights"]), 4 if model=="20B" else 26)
        shard = self.root / "first.safetensors"
        shard.write_bytes(b"original")
        idx = self.root / "model.safetensors.index.json"
        idx.write_text(json.dumps({"weight_map":{"demo":shard.name}}))
        small = dict(weights={shard.name:dict(bytes=8, sha256=scale.digest(shard))},
                     metadata={idx.name:scale.digest(idx)})
        study.verify_shards(self.root, small)
        shard.write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "Damaged checkpoint"):
            study.verify_shards(self.root, small)

    def test_budget_gates_and_missing_pilot(self):
        self.assertIn("BUDGET_PAUSED", self.call("35B", "pilot", "--spent", "10795"))
        self.assertFalse((self.folder("35B")/"pilot.json").exists())
        self.assertIn("GRADIENT_READY", self.call("35B", "pilot", "--spent", "10300",
                                                   "--setup", "700"))
        self.assertIn("PILOTS_PENDING", self.call("35B", "train"))
        for size in ("4B", "9B", "20B"):
            self.call(size, "pilot")
        for size in matched.BOOKS:
            self.assertIn("BUDGET_PAUSED", self.call(size, "train"))
            self.assertFalse((self.folder(size)/"study").exists())
        file = self.folder("9B") / "plan.json"
        data = scale.read(file)
        data["rank"] += 1
        file.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "Mismatched pilot"):
            self.call("20B", "train")

    def test_shared_horizon_recovery_and_collection(self):
        for size in matched.BOOKS:
            self.call(size, "pilot")
        save = scale.save

        def interrupt(folder, state):
            save(folder, state)
            if state["step"] == 2:
                raise InterruptedError

        with patch.object(scale, "save", interrupt), self.assertRaises(InterruptedError):
            self.call("20B", "train")
        matrices = []
        for size in matched.BOOKS:
            log = self.call(size, "train")
            if size == "20B":
                self.assertIn("step 2/4", log)
            self.assertIn("TRAINING_COMPLETE", log)
            folder = self.folder(size)/"study"
            matrices.append(scale.read(folder/"plan.json")["matrix"])
            self.assertIn("EVIDENCE_READY", self.call(size, "report"))
            with patch.object(matched, "load_checked", side_effect=AssertionError("retrained")):
                self.assertIn("TRAINING_COMPLETE", self.call(size, "train"))
        self.assertTrue(all(m == matrices[0] for m in matrices))
        result = scale.read(self.root/"comparison-test.json")
        self.assertEqual(set(result["models"]), set(matched.BOOKS))
        self.assertTrue(result["synthetic"])
        # Accidentally copying another size's results fails validation.
        file = self.folder("9B")/"study"/"evidence.zip"
        file.write_bytes((self.folder("4B")/"study"/"evidence.zip").read_bytes())
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            matched.collect(self.root, "test")

    def test_forecast_ignores_outcome(self):
        opts = argparse.Namespace(smoke=False, steps=48, study="ablation", seeds=[11,12,13],
                                  checkpoint_every=10)
        probe = dict(seconds_by_operation={k:[1.,2.] for k in
                     ("sampling","rescoring","learning","checkpoint")}, overhead_s=8)
        a = matched.estimate_rows(opts, dict(**probe, final=1), 1000, 500)
        b = matched.estimate_rows(opts, dict(**probe, final=0), 1000, 500)
        self.assertEqual(a,b)
        self.assertGreater(a["48"]["total_seconds"], a["8"]["total_seconds"])
        self.assertEqual(list(a),list(map(str,matched.HORIZONS)))


if __name__ == "__main__":
    unittest.main()
