"""Synthetic transfer observations. No device, timing corpus or host binary required."""
import io
import json
import math
import subprocess
import sys
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "bench"))
import fit_execution_transfer as fit
import validate_execution_transfer as validate


HEADER = "pci_id,format,epilogue,n,k,policy,launch,tokens,selected,measured_ns\n"
ROW = ("0x2782,q4k,store,128,256,a8,graph,1|2|3|4|5|6,"
       "rmma|r8|w4a8|ggml_mmq|ggml_vec|other,105|105|105|105|105|105\n")
SECOND = ROW.replace("0x2782", "0x2684").replace("a8,graph", "a16,stream")


def answer(launch, index):
    family = ("rmma", "r8", "w4a8", "ggml_mmq", "ggml_vec", "other")[index]
    a = dict(executed=family, launch=launch, route_policy="evidence", ns=200, finite_launch_ns=100)
    if family != "other":
        a["transfer"] = dict(family=family, inputs=[1.] + [0.] * 40 + [1.])
    return a


class TransferFit(unittest.TestCase):
    def test_independent_replay(self):
        train = fit.measurements(io.StringIO(HEADER + ROW))
        test = fit.measurements(io.StringIO(HEADER + SECOND.replace(",128,", ",256,")))
        validate.check_split(train, test)
        with self.assertRaisesRegex(ValueError, "PCI id"):
            validate.check_split(train, train)
        with self.assertRaisesRegex(ValueError, "matrix size"):
            validate.check_split(train, fit.measurements(io.StringIO(HEADER + SECOND)))

        calls = [dict(executed=route, ns=210, finite_launch_ns=105, forecast_ns=105,
                      forecast_method="finite_launch") for _, route, _ in test["stream"]]
        with patch.object(validate.prices, "predict", return_value=calls) as run:
            result = validate.evaluate(test, "default", {0x2684: "test"})
            self.assertEqual(run.call_args.args[:3], ("test", "stream", 0x2684))
            self.assertEqual(run.call_args.kwargs, {"policy": "a16", "finite_launch": True})
            self.assertEqual(result["all"]["ns"]["wape_pct"], 100)
            self.assertEqual(result["stream"]["forecast_ns"]["median_pct"], 0)
            self.assertEqual(result["w4a8"]["forecast_ns"]["count"], 1)
            calls[2]["executed"] = "other"
            with self.assertRaisesRegex(ValueError, "expected w4a8"):
                validate.evaluate(test, "default", {})

    def test_build_overrides(self):
        mapped = fit.analyzers(["89=ada", "86=ampere", "120=blackwell"])
        self.assertEqual(mapped[0x2782], "ada")
        self.assertEqual(mapped[0x2204], "ampere")
        self.assertEqual(mapped[0x2c02], "blackwell")
        for args in (["89=x", "89=y"], ["abc"], ["999=future"], ["89="]):
            with self.assertRaises(ValueError):
                fit.analyzers(args)

    def replay(self, rows, **override):
        batches = fit.measurements(io.StringIO(HEADER + rows))

        def run(cmd, *, input, **kwargs):
            launch = cmd[-1]
            self.assertEqual(cmd, ["host", "route-analyzer", "--execution", "--launch", launch])
            queries = [json.loads(line) for line in input.splitlines()]
            self.assertEqual([q["tokens"] for q in queries], [1, 2, 3, 4, 5, 6])
            for q in queries:
                self.assertIs(q["finite_launch"], True)
                self.assertEqual(q["policy"], "a8" if launch == "graph" else "a16")
            replies = [answer(launch, i) for i in range(len(queries))]
            replies[0].update(override)
            return subprocess.CompletedProcess(cmd, 0, "\n".join(map(json.dumps, replies)))

        with patch.object(subprocess, "run", run), redirect_stderr(io.StringIO()) as err:
            groups = fit.observations("host", batches)
        self.assertIn("Skipped 2", err.getvalue())
        return groups

    def test_header_and_finite_launch_target(self):
        text = fit.header(self.replay(ROW + SECOND))
        self.assertLessEqual(max(map(len, text.splitlines())), 100)
        self.assertEqual(text.count("// 2 samples"), 5)
        # Two identical observations, two equal nonzero predictors and no clipped residuals.
        expected = 2 * math.log(105 / 100) / (4 + 3.)
        for family in ("rmma", "r8", "w4a8", "ggml_mmq", "ggml_vec"):
            part = text.split(f"std::array<double, 42> {family} = {{")[1].split("};")[0]
            values = [float(v) for v in part.split(",") if v.strip()]
            self.assertEqual(values, [round(expected, 8)] + [0.] * 40 + [round(expected, 8)])

    def test_robust_fit(self):
        # Scalar solution after eight weighted updates with both signs of outlier.
        x = [1.] + [0.] * 41
        beta = fit.fit([(x, y) for y in (.11, -.19, .03, .24, .8)])
        self.assertAlmostEqual(beta[0], .04799994432264366, places=12)

    def test_bad_rows(self):
        for rows in (ROW + ROW, ROW.replace("1|2", "1|1"), ROW.replace("1|2", "1"),
                     ROW.replace("105", "nan"), ROW.replace("105", "0"), ROW.replace("a8,", "a4,")):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                fit.measurements(io.StringIO(HEADER + rows))

    def test_invalid_replay_and_single_board(self):
        with self.assertRaisesRegex(ValueError, "two distinct"):
            self.replay(ROW)
        for bad in (dict(executed="other"), dict(launch="stream"), dict(route_policy="legacy"),
                    dict(ns=False), dict(finite_launch_ns=0), dict(transfer=None),
                    dict(transfer=dict(family="rmma", inputs=[math.inf] * 42)),
                    dict(transfer=dict(family="rmma", inputs=[1.] * 41))):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.replay(ROW + SECOND, **bad)


if __name__ == "__main__":
    unittest.main()
