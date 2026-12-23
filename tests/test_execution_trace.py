"""Replay server-start selectors with no model, GPU or analyzer binary."""
import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/bench"))
import execution_trace as trace
from release_policy import release_route_policy

RELEASE = release_route_policy()


BOARD = ("facts.pci_device_id\t10114\nfacts.chip\tad104\nfacts.sms\t60\n"
         f"options.maintainer.route_policy\t{RELEASE}\n")
GATE = ("routes.q4k allowa8 swiglu 3584x1024 of 7168 ggml_blocks_v1 speed\t"
        "1-1 r8.w4r1, 2-16 rmma.m1.n2.w2x2; prefill 1024 ggml_mmq")
HEAD = ("routes.q6k a16only store 248320x1024 of 248320 ggml_planes_v1 speed\t"
        "1-8 rmma.m1.n1.w1x8, 9-16 rmma.m1.n2.w1x4; prefill 1024 rmma.m1.n8.w4x1")
LANES = ("routes.iq4xs allowa8 add 5120x6144 of 6144 ggml_planes_v1 speed\t"
         "1-16 ggml_mmq; one lane 1-16 rmma.m1.n2.w1x4; "
         "several lanes 1-8 r8.w4r1, 9-16 ggml_mmq; prefill 1024 ggml_mmq")


def start(*keys, board=BOARD):
    routes = "\n".join([f"routes.problems\t{len(keys)}", *keys]) + "\n"
    return dict(event="server_start", decision=dict(canonical=board, routes=routes))


def answer(route, **updates):
    row = dict(chip="ad104", sms=60, chip_from_pci=True, launch="graph", route_policy=RELEASE,
               asked=route, executed=route, demotion="none", source="analyzer", ns=123.5)
    return dict(row, **updates)


class ExecutionTrace(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.log = Path(tmp.name) / "samples.jsonl"

    def invoke(self, records, *args, answers=None, status=0, failed=False):
        self.log.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
        command = ["--log", str(self.log), "--pci-id", "0x2782", *args]
        if answers is not None:
            command += ["--analyzer", "host", "--launch", "graph"]
        response = "\n".join(json.dumps(a) for a in answers or [])
        stdout, stderr = io.StringIO(), io.StringIO()
        with (contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr),
              patch.object(trace.subprocess, "run") as run):
            run.return_value = subprocess.CompletedProcess([], int(failed), response)
            try:
                code = trace.main(command)
            except SystemExit as error:
                code = error.code
        self.assertEqual(code, status, stderr.getvalue())
        if status == 2:
            self.assertFalse(stdout.getvalue())
            self.assertTrue(stderr.getvalue())
            return
        if answers is None:
            run.assert_not_called()
            return [json.loads(s) for s in stdout.getvalue().splitlines()]
        self.assertEqual(run.call_args.args[0], ["host", "route-analyzer", "--execution",
                                                 "--launch", "graph"])
        return json.loads(stdout.getvalue())

    def test_last_start_preserves_head_and_packed_gate(self):
        rows = self.invoke([start(LANES), start(GATE, HEAD), {"event": "request_end"}],
                           "--tokens", "1,16", "--lanes", "1")
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[0], dict(pci_id=10114, format="q4k", epilogue="swiglu",
                                      n=3584, k=1024, parent_rows=7168, policy="a8",
                                      tokens=1, lanes=1, prefill=False,
                                  **({"relative": True} if RELEASE == "relative" else {})))
        self.assertEqual(rows[-1], dict(pci_id=10114, format="q6k", epilogue="store",
                                       n=248320, k=1024, parent_rows=248320, policy="a16",
                                       tokens=16, lanes=1, prefill=False,
                                   **({"relative": True} if RELEASE == "relative" else {})))

    def test_lanes_and_prefill(self):
        for lanes, route in [(0, "ggml_mmq"), (1, "rmma.m1.n2.w1x4"), (4, "r8.w4r1")]:
            report = self.invoke([start(LANES)], "--tokens", "8", "--lanes", str(lanes),
                                 answers=[answer(route)])
            row = report["rows"][0]
            self.assertEqual((row["recorded"], row["query"]["lanes"]), (route, lanes))
            self.assertEqual(row["query"]["parent_rows"], 6144)
        report = self.invoke([start(HEAD)], "--prefill", answers=[answer("rmma.m1.n8.w4x1")])
        query = report["rows"][0]["query"]
        self.assertEqual((query["prefill"], query["tokens"], query["lanes"]), (True, 1024, 0))

    def test_native_a4_and_memory_slice(self):
        key = ("routes.nvfp4 allowa4 store 3584x1024 of 3584 block_scale_k16_m128x4_v1 speed\t"
               "1-16 w4a4.64x64; prefill 1024 w4a4.64x64")
        record = start(key, board=BOARD + "facts.global_bytes\t8589934592\n")
        query, = self.invoke([record], "--tokens", "1")
        self.assertEqual((query["policy"], query["global_bytes"]), ("a4", 8589934592))

    def test_no_extrapolation_or_partial_output(self):
        for key in [GATE.replace("2-16", "2-8"), GATE.replace("2-16", "1-16"),
                    GATE.replace("2-16", "2-17"), GATE.replace("2-16", "16-2"),
                    GATE.replace("7168", "3584"), GATE.replace("speed", "invariant"),
                    GATE.replace("speed", "speed planes+2,0,0"),
                    GATE.replace("ggml_blocks_v1", "ggml_planes_v1"),
                    GATE.replace("allowa8", "invalid"), GATE.replace("rmma.m1.n2.w2x2", "none"),
                    LANES.replace("one lane 1-16", "one lane 1-8"), HEAD]:
            with self.subTest(key=key):
                self.invoke([start(HEAD, key)], "--tokens", "16", status=2)
        for args in [("--tokens", "17"), ("--tokens", "1,1"), ("--tokens", "1", "--lanes", "2"),
                     ("--prefill", "--lanes", "1")]:
            self.invoke([start(GATE)], *args, status=2)

    def test_invalid_or_overridden_start(self):
        incomplete = start(HEAD)
        incomplete["decision"]["routes"] += GATE + "\n"
        for record in [incomplete, start(), {"event": "server_start"},
                       start(HEAD, board=BOARD.replace("10114", "9860")),
                       start(HEAD, board=BOARD + "facts.pci_device_id\t10114\n"),
                       *(start(HEAD, board=BOARD.replace(RELEASE, other))
                         for other in {"evidence", "relative", "legacy"} - {RELEASE}),
                       start(HEAD, board=BOARD + "taint.maintainer\t1\n")]:
            self.invoke([start(GATE), record], "--tokens", "1", status=2)

    def test_audit_distinguishes_selection_resolution_and_missing_price(self):
        answers = [answer("ggml_vec", finite_launch_ns=91, forecast_ns=89.75, forecast_method="transfer"),
                   answer("rmma.m1.n1.w1x8", executed="other", demotion="workspace",
                          ns=None, source="unavailable", reason="unpriced_execution",
                          finite_launch_ns=None, forecast_ns=None, forecast_method="unavailable")]
        report = self.invoke([start(GATE, HEAD)], "--tokens", "1", "--finite-launch",
                             answers=answers, status=1)
        self.assertEqual((report["route_mismatches"], report["demotions"],
                          report["missing_prices"]), (1, 1, 1))
        first, second = report["rows"]
        self.assertTrue(first["mismatch"])
        self.assertEqual(first["finite_launch_ns"], 91)
        self.assertEqual((first["forecast_ns"], first["forecast_method"]), (89.75, "transfer"))
        self.assertFalse(second["mismatch"])
        self.assertEqual(second["reason"], "unpriced_execution")
        self.assertEqual((second["forecast_ns"], second["forecast_method"]), (None, "unavailable"))

    def test_forecast_is_opt_in_and_does_not_replace_a_missing_price(self):
        route = "r8.w4r1"
        row = answer(route, finite_launch_ns=87, forecast_ns=87, forecast_method="finite_launch",
                     source="unavailable", ns=None, reason="unpriced_execution")
        report = self.invoke([start(GATE)], "--tokens", "1", "--finite-launch",
                             answers=[row], status=1)
        self.assertEqual(report["missing_prices"], 1)
        self.assertEqual(report["rows"][0]["forecast_ns"], 87)
        self.assertTrue(report["rows"][0]["query"]["finite_launch"])
        self.invoke([start(GATE)], "--tokens", "1", answers=[row], status=2)
        for bad in [answer(route, finite_launch_ns=87), dict(row, forecast_ns=None),
                    dict(row, forecast_ns=False), dict(row, forecast_ns=0),
                    dict(row, forecast_ns=float("inf")), dict(row, forecast_method="invalid"),
                    dict(row, forecast_method="unavailable")]:
            with self.subTest(bad=bad):
                self.invoke([start(GATE)], "--tokens", "1", "--finite-launch",
                            answers=[bad], status=2)

    def test_rejects_bad_analyzer_output(self):
        good = answer("r8.w4r1")
        for rows in [[], [good, good], [{"error": "failed"}], [dict(good, sms=58)],
                     [dict(good, launch="stream")], [dict(good, ns=None)],
                     [dict(good, ns=-1)], [dict(good, ns=True)], [dict(good, ns=float("nan"))]]:
            self.invoke([start(GATE)], "--tokens", "1", answers=rows, status=2)
        self.invoke([start(GATE)], "--tokens", "1", answers=[good], failed=True, status=2)

    def test_audit_rejects_forecasts_inconsistent_with_prices(self):
        row = answer("r8.w4r1", finite_launch_ns=124, forecast_ns=123.5, forecast_method="execution")
        self.invoke([start(GATE)], "--tokens", "1", "--finite-launch", answers=[row])
        for bad in [dict(row, forecast_ns=124), dict(row, forecast_method="finite_launch"),
                    dict(row, forecast_method="unavailable", forecast_ns=None),
                    dict(row, forecast_method="transfer", finite_launch_ns=None),
                    dict(row, forecast_method="transfer", forecast_ns=200),
                    dict(row, finite_launch_ns=True), dict(row, finite_launch_ns=2**64)]:
            with self.subTest(bad=bad):
                self.invoke([start(GATE)], "--tokens", "1", "--finite-launch", answers=[bad], status=2)


if __name__ == "__main__":
    unittest.main()
