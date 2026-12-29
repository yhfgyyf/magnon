"""Offline protocol and accounting checks for bench_hy4_kv.py."""

import io
import json
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import bench_hy4_kv as bench


class BenchTest(unittest.TestCase):
    def test_sse_counts_content_events_not_tokens(self):
        samples = [
            {"id": "r", "choices": [{"delta": {"role": "assistant"}}]},
            {"id": "r", "choices": [{"delta": {"content": "one two"}}]},
            {"id": "r", "choices": [{"delta": {"content": " three"}}]},
            {"id": "r", "choices": [{"delta": {}, "finish_reason": "length"}],
             "usage": {"prompt_tokens": 150, "completion_tokens": 3,
                       "prompt_tokens_details": {"cached_tokens": 144}}},
        ]
        raw = b"".join(b"data: " + json.dumps(x).encode() + b"\n\n" for x in samples)
        with patch.object(bench.time, "perf_counter", side_effect=[2, 7]):
            data = bench.read_stream(io.BytesIO(raw + b"data: [DONE]\n"), 1)
        self.assertEqual(data["sse_s"], [1, 6])
        self.assertEqual(data["max_gap_ms"], 5000)
        self.assertEqual(data["text"], "one two three")
        self.assertEqual(data["completion_tokens"], 3)
        self.assertEqual(data["cached_tokens"], 144)
        with self.assertRaises(ValueError):
            bench.read_stream(io.BytesIO(raw), 0)
        with self.assertRaisesRegex(ValueError, "capacity"):
            bench.read_stream(io.BytesIO(b'data: {"error":"capacity"}\n'), 0)

    def test_server_times_are_independent_of_sse_coalescing(self):
        lines = ["HY4_QUEUED req_id=r t_us=100\n", "HY4_ADMIT req_id=r t_us=200 prompt=17 cached=0 slot=0\n",
                 "HY4_PROGRESS req_id=r t_us=300 start_us=200 phase=prefill prompt=17 cached=0 "
                 "input=16 emitted=0 accepted=0 suffix=0 bypass=0 ids=[]\n"]
        for i in range(1, 513):
            lines.append(f"prefix HY4_PROGRESS req_id=r t_us={i * 1000} start_us={i * 1000 - 500} "
                         f"phase=decode prompt=17 cached=0 input=0 emitted={i} accepted=1 "
                         f"suffix=0 bypass=1 ids=[{i}]\n")
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "progress.log"
            log.write_text("".join(lines))
            r = {"id": "r", "completion_tokens": 512, "output_ids": list(range(1, 513))}
            bench.attach_progress(log, [r])
            self.assertAlmostEqual(r["stable_tps"], 1000)
            self.assertAlmostEqual(r["server_max_gap_ms"], 1)
            self.assertAlmostEqual(r["server_queue_s"], 0.0001)
            self.assertAlmostEqual(r["server_ttft_s"], 0.0009)
            r["output_ids"][0] = 0
            with self.assertRaises(ValueError):
                bench.attach_progress(log, [r])

    def test_gap_percentile_and_reproducible_ids(self):
        stats = bench.gap_stats([0.0, 0.125, 0.25, 4.0])
        self.assertEqual(stats["p99_gap_ms"], 3750)
        self.assertEqual(stats["p50_gap_ms"], 125)
        self.assertIsNone(bench.gap_stats([0.0])["max_gap_ms"])
        a = bench.exact_ids(128, 1)
        self.assertEqual(len(a), 128)
        self.assertEqual(a, bench.exact_ids(128, 1))
        self.assertNotEqual(a, bench.exact_ids(128, 2))

    def test_parity_compares_bodies_ids_and_acceptance(self):
        samples = list(bench.plan("parity", 65536, 8))
        self.assertEqual([len(s[0]["prompt"]) for _, s in samples][-5:], [4095, 4096, 4097, 8193, 32769])
        row = dict(name="4096", body_sha256="same", output_ids=[2, 1], finish_reason="length",
                   progress=[dict(accepted=1)])
        bench.check_parity([row], [row])
        for change in (dict(body_sha256="other"), dict(output_ids=[3, 1]),
                       dict(progress=[dict(accepted=2)]), dict(finish_reason="eos")):
            with self.assertRaises(ValueError):
                bench.check_parity([dict(row, **change)], [row])

    def test_replay_checks_first_token_and_length(self):
        for ids, first, count in (([1, 2], None, 0), ([3, 2], 0, 1),
                                  ([1, 3], 1, 1), ([1], 1, 1), ([1, 2, 3], 2, 1)):
            record = {"output_ids": ids}
            self.assertEqual(bench.check_replay(record, {"output_ids": [1, 2]}), count == 0)
            self.assertEqual(record["first_id_diff_vs_cold"], first)
            self.assertEqual(record["id_mismatches_vs_cold"], count)

    def test_exact_pressure_has_same_ids_as_reference(self):
        for case, n in (("F1", 21760), ("F1_fit", 21504)):
            labels = list(bench.plan(case, 65536, 8))
            self.assertEqual(labels[0][1], labels[6][1])
            self.assertEqual(labels[-1], next(bench.plan(case + "_reference", 1048576, 8)))
            self.assertEqual([s["delay"] for s in labels[-1][1]], [0, 0.03, 0.06])
            self.assertEqual([len(s["prompt"]) for s in labels[-1][1]], [n] * 3)

    def test_mixed_streams_have_shared_wall_and_must_overlap(self):
        args = Namespace(port=1, progress_log=None)
        def endpoint(port, path, *args):
            return {"/server_info": {"speculative_num_draft_tokens": 8},
                    "/v1/models": {"data": [{"id": "hy4", "max_model_len": 1048576}]},
                    "/metrics": {"sglang:num_running_reqs": 0, "sglang:num_queue_reqs": 0},
                    "/flush_cache": {}}[path]

        def streams(port, model, specs, ready):
            return [dict(name=s["name"], hot=s.get("hot"), wall_s=5, ttft_s=0.1,
                         start_s=dispatch if s.get("cold") else 0, sse_s=[0.1, 3.1],
                         max_gap_ms=3000, completion_tokens=s["limit"]) for s in specs]

        with patch.object(bench, "request", endpoint), patch.object(bench, "batch", streams), \
                redirect_stdout(io.StringIO()):
            dispatch = 0.35
            result = {"case": "C1"}
            bench.run_case(args, result)
            self.assertEqual(len(result["warmups"]), 4)
            self.assertEqual(result["max_gap_ms"], 3000)
            self.assertAlmostEqual(result["agg_tps"], (256 * 4 + 16) / 5.35)
            dispatch = 4
            with self.assertRaisesRegex(ValueError, "overlap"):
                bench.run_case(args, {"case": "C1"})

    def test_failure_persisted_and_never_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            args = ["--port", "31234", "--cases", "C1", "--out", tmp]
            with patch.object(bench, "run_case", side_effect=ValueError("bad data")):
                self.assertEqual(bench.main(args), 1)
            file = Path(tmp) / "C1.json"
            data = json.loads(file.read_text())
            self.assertFalse(data["ok"])
            self.assertIn("bad data", data["error"])
            with self.assertRaises(SystemExit):
                bench.main(args)
            self.assertEqual(json.loads(file.read_text()), data)


if __name__ == "__main__":
    unittest.main()
