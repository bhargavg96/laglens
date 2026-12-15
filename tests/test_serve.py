"""HTTP transport is mocked. No endpoint, GPU or model is used."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from laglens import schedule, serve


def reply(texts):
    # Reverse transport order to exercise alignment by completion index.
    choices = [dict(index=i, text=text, finish_reason="stop") for i, text in enumerate(texts)]
    body = dict(choices=choices[::-1], usage=dict(prompt_tokens=25, completion_tokens=7))
    return io.BytesIO(json.dumps(body).encode())


class ServingTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.trace = Path(directory.name) / "trace.jsonl"

    def run_client(self, *flags, trace=None, pairs=1):
        output = io.StringIO()
        with redirect_stdout(output), redirect_stderr(io.StringIO()):
            serve.main(["--model", "mock", "--out", str(trace or self.trace),
                        "--pairs", str(pairs), "--group-size", "2", "--concurrency", "2",
                        *flags])
        return json.loads(output.getvalue())

    @patch("laglens.serve.time.sleep")
    @patch("laglens.serve.urlopen")
    def test_paired_tool_and_accounting(self, fetch, sleep):
        def fake_server(request, timeout):
            self.assertEqual(request.full_url, "http://127.0.0.1:8000/v1/completions")
            body = json.loads(request.data)
            if body["seed"] == 0:
                self.assertEqual(body["n"], 2)
                self.assertTrue(body["prompt"].endswith("PARCEL 1000\nLOOKUP"))
                return reply([" 1000", "bad call"])
            self.assertEqual(body["seed"], 1)
            self.assertEqual(body["n"], 1)
            self.assertTrue(body["prompt"][0].endswith("RESULT 183\nANSWER"))
            self.assertTrue(body["prompt"][1].endswith("RESULT MISS\nANSWER"))
            return reply(["183", "183"])  # Guessing after a bad call earns zero.

        fetch.side_effect = fake_server
        result = self.run_client()
        rows = [json.loads(line) for line in self.trace.read_text().splitlines()]
        self.assertEqual(result["config"]["order_seed"], 11)
        self.assertFalse(result["config"]["fixed_order"])
        self.assertEqual([(r["id"], r["lane"], r["delay_ms"]) for r in rows],
                         [(0, "B", 250), (1, "A", 0)])
        self.assertTrue(all(r["duration_ms"] > 0 and r["rewards"] == [1, 0] for r in rows))
        self.assertCountEqual([call.args[0] for call in sleep.call_args_list], [0, .25])
        self.assertEqual(result["tokens"], 28)
        self.assertEqual(result["prompt_tokens"], 100)
        self.assertNotIn("usd", result)
        self.assertEqual(fetch.call_args_list[0].args[0].get_method(), "POST")
        replay = schedule.audit(schedule.load_trace(self.trace), "keep", 2, 3, 100)
        self.assertEqual(replay["admitted"], {"A": 1, "B": 1})
        self.assertEqual(replay["admitted_tokens"], result["tokens"])

    @patch("laglens.serve.time.sleep")
    @patch("laglens.serve.urlopen")
    def test_dispatch_keeps_pairs_and_sampling_seeds(self, fetch, sleep):
        fetch.side_effect = lambda *a, **kw: reply(["a", "b"])
        for run, (flags, expected) in enumerate([
            ([], "BAABAB"), (["--order-seed", "42"], "ABBABA"),
            (["--order-seed", "11"], "BAABAB"), (["--fixed-order"], "ABABAB"),
        ]):
            path = self.trace.with_name(f"trace-{run}.jsonl")
            self.run_client(*flags, trace=path, pairs=3)
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual("".join(r["lane"] for r in rows), expected)
            self.assertEqual([r["id"] for r in rows], list(range(6)))
            self.assertEqual([r["parcel"] for r in rows], [str(1000 + i // 2) for i in range(6)])
            seeds = [json.loads(c.args[0].data)["seed"] for c in fetch.call_args_list]
            self.assertCountEqual(seeds, list(range(6)) * 2)
            fetch.reset_mock()

    @patch("laglens.serve.urlopen")
    def test_failure_leaves_no_partial_trace(self, fetch):
        fetch.side_effect = lambda *a, **kw: reply(["missing sibling"])
        with self.assertRaisesRegex(RuntimeError, "no trace written"):
            self.run_client()
        self.assertFalse(self.trace.exists())

    @patch("laglens.serve.urlopen")
    def test_refuse_existing_trace_before_requests(self, fetch):
        self.trace.write_text("prior run")
        with self.assertRaises(SystemExit):
            self.run_client()
        fetch.assert_not_called()
        self.assertEqual(self.trace.read_text(), "prior run")

    def test_throughput_uses_wall_time(self):
        rows = [dict(lane=lane, duration_ms=t, rewards=[1, 0], tokens=25, prompt_tokens=50)
                for lane in "AB" for t in (1000, 2000)]
        summary = serve.summarize(rows, seconds=2, fleet_usd_hour=3.6)
        self.assertEqual(summary["A"], dict(p50_ms=1000, p95_ms=2000, accuracy=.5))
        self.assertEqual(summary["tokens_per_s"], 50)
        self.assertEqual(summary["usd_per_million_generated"], 20)
