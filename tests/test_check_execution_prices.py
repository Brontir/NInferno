"""Synthetic route-tune passes. Pass a host analyzer to also check the JSONL/CLI round trip."""
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "bench"))
import check_execution_prices as check
from release_policy import release_route_policy

HOST = None
# The ring tile takes a verify of the GGUF block formats, and the analyzer has no price for it.
FORMAT = "q4"
CASES = [(FORMAT, "store", 4096, 4096, t) for t in (4, 9, 16, 24)]


class ExecutionPrices(unittest.TestCase):
    @staticmethod
    def run_id(i, policy="evidence"):
        # The tuner names the policy it selected under in every run id; None is a run id of
        # a tuner before that, which named only a policy other than the release's of its day.
        return f"run{i}" + (f"-policy.{policy}" if policy else "")

    def relabelled(self, policy):
        args = self.grid(["ran"] * 4)
        for path in [*args.selected, *args.routes]:
            path.write_text(path.read_text().replace(self.run_id(0), self.run_id(0, policy)))
        return args

    def test_only_passes_selected_under_evidence_are_priced(self):
        self.assertEqual(len(check.measurements(self.grid(["ran"] * 4))[2]), 4)
        for policy in {"relative", "legacy", release_route_policy()} - {"evidence"}:
            with self.assertRaisesRegex(ValueError, "a policy other than evidence"):
                check.measurements(self.relabelled(policy))
        # A run id without the label names no policy, whatever the release selects with now.
        old = self.relabelled(None)
        with self.assertRaisesRegex(ValueError, "names no route policy"):
            check.measurements(old)
        old.unlabelled_policy = "legacy"
        with self.assertRaisesRegex(ValueError, "a policy other than evidence"):
            check.measurements(old)
        old.unlabelled_policy = "evidence"
        self.assertEqual(len(check.measurements(old)[2]), 4)

    def grid(self, routes):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        args = SimpleNamespace(launch="graph", selected=[], routes=[], shapes=root / "grid",
                               points="4,9,16,24")
        args.shapes.write_text(f"{FORMAT} a16 store 4096 4096\n")
        header = "format,compute,epilogue,n,k,T,run,device,pci_device_id,"
        for i, us in enumerate((10, 20, 90)):
            sel, timed = root / f"s{i}", root / f"r{i}"
            picks = header + "asked,selected\n"
            times = header + "route,median_us,protocol,calls,samples\n"
            for case, route in zip(CASES, routes, strict=True):
                key = (f"{FORMAT},a8,store,4096,4096,{case[-1]},{self.run_id(i)},"
                       "ad104:60sm,0x2782,")
                picks += f"{key}requested,{route}\n"
                times += f"{key}requested,1,graph,4,7\n{key}{route},{us},graph,4,7\n"
            sel.write_text(picks)
            timed.write_text(times)
            args.selected.append(sel)
            args.routes.append(timed)
        return args

    def test_incomplete_pass(self):
        args = self.grid(["ran"] * 4)
        args.points += ",32"  # absent even from the first pass, in both CSVs
        with self.assertRaisesRegex(ValueError, "missing"):
            check.measurements(args)
        args.points = "4,9,16,24"
        path = args.routes[-1]
        path.write_text(path.read_text().rsplit("\n", 2)[0] + "\n")
        with self.assertRaisesRegex(ValueError, "without timings"):
            check.measurements(args)

    def test_paired_errors(self):
        _, _, selected, measured, _ = check.measurements(self.grid(["ran"] * 4))
        self.assertEqual(measured, dict.fromkeys(CASES, 20000))
        answers = [dict(executed="ran", source=s, ns=ns, rank_first=r, rank_ns=proxy)
                   for s, ns, r, proxy in [("analyzer", 20000, "ran", 20000),
                                           ("selector", 25000, "other", 10000),
                                           ("unavailable", None, "other", 80000),
                                           ("analyzer", 40000, None, None)]]
        report = check.score(selected, measured, answers)
        self.assertEqual(report["unavailable"], 1)
        self.assertEqual(report["priced"], dict(count=3, median_pct=25, p95_pct=100))
        self.assertEqual(report["paired"]["execution"], dict(count=2, median_pct=12.5, p95_pct=25))
        self.assertEqual(report["paired"]["rank_proxy"], dict(count=2, median_pct=25, p95_pct=50))
        self.assertEqual(report["disagreements"]["execution"]["count"], 1)
        answers[2]["executed"] = "requested"  # identity still matters without a price
        with self.assertRaisesRegex(ValueError, "analyzer executed"):
            check.score(selected, measured, answers)

    def test_residency_preserves_denominators(self):
        _, _, selected, measured, _ = check.measurements(self.grid(["ran"] * 4))
        answers = []
        for ns, trial in [(40000, 20000), (20000, None), (None, 30000), (None, None)]:
            source = "selector" if ns else "unavailable"
            row = dict(route="ran", executed="ran", source=source, ns=ns, residency=dict(ns=trial))
            answers.append(dict(executed="ran", source=source, ns=ns, rank_first=None,
                                rank_ns=None, comparison=dict(candidates=[row])))
        result = check.score(selected, measured, answers, details=True, residency=True)
        self.assertEqual(result["priced"], dict(count=2, median_pct=50, p95_pct=100))
        r = result["residency"]
        self.assertEqual(r["all_estimates"], dict(count=2, median_pct=25, p95_pct=50))
        self.assertEqual(r["paired_execution"], dict(count=1, median_pct=100, p95_pct=100))
        self.assertEqual(r["paired_residency"], dict(count=1, median_pct=0, p95_pct=0))
        self.assertEqual(r["trial_on_priced"], dict(count=2, median_pct=0, p95_pct=0))
        self.assertEqual(result["details"][2]["residency_ns"], 30000)
        answers[0]["comparison"]["candidates"][0]["executed"] = "demoted"
        with self.assertRaisesRegex(ValueError, "comparison differs"):
            check.score(selected, measured, answers, residency=True)

    def test_finite_launch_errors(self):
        _, _, selected, measured, _ = check.measurements(self.grid(["ran"] * 4))
        answers = [dict(executed="ran", source=("analyzer" if ns else "unavailable"),
                        ns=ns, rank_first=None, rank_ns=None, finite_launch_ns=trial,
                        forecast_ns=trial or ns, forecast_method=method)
                   for ns, trial, method in [(40000, 20000, "finite_launch"), (20000, None, "execution"),
                                             (None, 30000, "finite_launch"), (None, None, "unavailable")]]
        measured[CASES[1]] = 80000
        report = check.score(selected, measured, answers, details=True, finite_launch=True)
        finite = report["finite_launch"]
        self.assertEqual(finite["available"], 2)
        self.assertEqual(finite["paired_execution"]["count"], 1)
        self.assertEqual(finite["paired_execution"]["wape_pct"], 100)
        self.assertEqual(finite["paired_finite_launch"]["wape_pct"], 0)
        self.assertEqual(report["details"][2]["finite_launch_ns"], 30000)
        self.assertEqual(report["forecast"]["coverage_pct"], 75)
        missing = check.score({CASES[-1]: "ran"}, measured, answers[-1:], finite_launch=True)
        self.assertEqual(missing["forecast"]["coverage_pct"], 0)
        empty = dict(count=0, median_pct=None, p95_pct=None, wape_pct=None)
        self.assertEqual(missing["forecast"]["paired_execution"], empty)
        self.assertEqual(missing["forecast"]["paired_forecast"], empty)
        answers[1].update(finite_launch_ns=40000, forecast_ns=40000, forecast_method="finite_launch")
        finite = check.score(selected, measured, answers, finite_launch=True)["finite_launch"]
        self.assertEqual(finite["paired_execution"]["wape_pct"], 80)
        self.assertEqual(finite["paired_finite_launch"]["wape_pct"], 40)
        answers[1]["finite_launch_ns"] = True
        with self.assertRaisesRegex(ValueError, "finite launch"):
            check.score(selected, measured, answers, finite_launch=True)

    def test_forecast_uses_its_own_pairs_and_preserves_coverage(self):
        selected = dict.fromkeys(CASES, "ran")
        measured = dict(zip(CASES, [20000, 80000, 20000, 20000]))
        # A finite launch without a baseline contributes to coverage only.
        answers = [dict(executed="ran", source=("analyzer" if ns else "unavailable"),
                        ns=ns, rank_first=None, rank_ns=None, finite_launch_ns=finite,
                        forecast_ns=forecast, forecast_method=method)
                   for ns, finite, forecast, method in [(40000, 20000, 15000.0, "transfer"),
                                                        (20000, None, 20000, "execution"),
                                                        (None, 22000, 22000, "finite_launch"),
                                                        (None, None, None, "unavailable")]]
        report = check.score(selected, measured, answers, details=True, finite_launch=True)
        forecast = report["forecast"]
        self.assertEqual((forecast["available"], forecast["coverage_pct"]), (3, 75))
        self.assertEqual(forecast["by_method"],
                         dict(execution=1, finite_launch=1, unavailable=1, transfer=1))
        self.assertEqual(forecast["paired_execution"],
                         dict(count=2, median_pct=87.5, p95_pct=100, wape_pct=80))
        self.assertEqual(forecast["paired_forecast"],
                         dict(count=2, median_pct=50, p95_pct=75, wape_pct=65))
        self.assertEqual(report["finite_launch"]["paired_execution"]["wape_pct"], 100)
        self.assertEqual(report["details"][0]["forecast_ns"], 15000)
        self.assertEqual(report["details"][0]["forecast_method"], "transfer")
        self.assertIsNone(report["details"][3]["forecast_ns"])
        self.assertEqual(report["priced"]["count"], 2)

    def test_forecast_consistency_and_transfer_cap(self):
        def score(ns, finite, forecast, method):
            answer = dict(executed="ran", source="analyzer" if ns else "unavailable", ns=ns,
                          rank_first=None, rank_ns=None, finite_launch_ns=finite,
                          forecast_ns=forecast, forecast_method=method)
            return check.score({CASES[0]: "ran"}, {CASES[0]: 100}, [answer], finite_launch=True)

        for value in (62.5, 160, math.nextafter(62.5, 0), math.nextafter(160, math.inf)):
            self.assertEqual(score(120, 100, value, "transfer")["forecast"]["available"], 1)
        # A forecast retains the unrounded price when the two estimates round to the same ns.
        self.assertEqual(score(100.5, 101, 100.5, "execution")["forecast"]["available"], 1)
        for row in [(100, None, 101, "execution"), (100, 90, 100, "execution"),
                    (100, 90, 91, "finite_launch"), (100.5, 101, 101, "finite_launch"),
                    (100, None, 100, "finite_launch"), (None, 90, 90, "execution"),
                    (100, None, None, "unavailable"), (None, 90, None, "unavailable"),
                    (100, 100, 62.49, "transfer"), (100, 100, 160.01, "transfer"),
                    (None, 100, 100, "transfer"), (100, None, 100, "transfer")]:
            with self.subTest(row=row), self.assertRaisesRegex(ValueError, "forecast"):
                score(*row)

    def test_forecast_contract(self):
        selected, measured = {CASES[0]: "ran"}, {CASES[0]: 20000}
        base = dict(executed="ran", source="analyzer", ns=20000, rank_first=None, rank_ns=None)
        plain = check.score(selected, measured, [base], details=True)
        self.assertNotIn("forecast", plain)
        self.assertNotIn("forecast_method", plain["details"][0])
        for fields in [{}, dict(forecast_ns=7), dict(forecast_method="execution"),
                       dict(forecast_method="unknown", forecast_ns=7),
                       dict(forecast_method=["transfer"], forecast_ns=7),
                       dict(forecast_method="unavailable", forecast_ns=7),
                       *(dict(forecast_method="transfer", forecast_ns=value)
                         for value in (None, False, True, 0, -1, "7", float("nan"), float("inf")))]:
            with self.subTest(fields=fields), self.assertRaisesRegex(ValueError, "forecast"):
                check.score(selected, measured, [dict(base, finite_launch_ns=7, **fields)],
                            finite_launch=True)
        with self.assertRaisesRegex(ValueError, "unexpected forecast"):
            check.score(selected, measured, [dict(base, forecast_ns=7, forecast_method="transfer")])

    def test_a16_requires_matching_passes(self):
        args = self.grid(["ran"] * 4)
        args.policy = "a16"
        for path in args.selected:
            path.write_text(path.read_text().replace(",a8,", ",a16,"))
        with self.assertRaisesRegex(ValueError, "a16 projection"):
            check.measurements(args)
        for path in args.routes:
            path.write_text(path.read_text().replace(",a8,", ",a16,"))
        self.assertEqual(len(check.measurements(args)[2]), 4)

    def test_host_round_trip(self):
        if not HOST:
            self.skipTest("pass the host analyzer path to test the CLI")
        answers = check.predict(HOST, "graph", 0x2782, CASES)
        with self.assertRaisesRegex(ValueError, "differs from the registry"):
            check.predict(HOST, "graph", 0x2782, CASES, "ad104:30sm")
        args = self.grid([a["executed"] for a in answers])
        report = json.loads(subprocess.check_output([
            sys.executable, "-B", check.__file__, "--analyzer", HOST, "--shapes", args.shapes,
            "--points", args.points, "--selected", *args.selected, "--routes", *args.routes,
            "--residency", "--finite-launch"]))
        self.assertEqual((report["passes"], report["cases"]), (3, 4))
        self.assertEqual(report["policy"], "a8")
        self.assertEqual(report["forecast"]["available"], 4)
        self.assertGreater(report["priced"]["count"], 0)
        self.assertEqual(report["priced"]["count"], report["residency"]["trial_on_priced"]["count"])

    def test_recorded_epilogues_and_protocols(self):
        args = self.grid(["ran"] * 4)
        args.shapes.write_text(f"{FORMAT} a16 add 4096 4096\n{FORMAT} a16 swiglu 4096 4096\n")
        for path in args.selected + args.routes:
            header, data = path.read_text().split("\n", 1)
            second = data.replace(",store,", ",swiglu,").replace(",graph,4,", ",flushed,1,")
            path.write_text(header + "\n" + data.replace(",store,", ",add,") + second)
        with self.assertRaisesRegex(ValueError, "protocol"):
            check.measurements(args)
        args.launch = "recorded"
        _, _, selected, _, protocols = check.measurements(args)
        self.assertEqual(len(selected), 8)
        self.assertEqual({(c[1], kind) for c, kind in protocols.items()},
                         {("add", "graph"), ("swiglu", "flushed")})
        path = args.routes[1]
        path.write_text(path.read_text().replace(",flushed,1,", ",graph,4,"))
        with self.assertRaisesRegex(ValueError, "protocol"):
            check.measurements(args)


if __name__ == "__main__":
    if len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
        HOST = sys.argv.pop(1)
    unittest.main()
