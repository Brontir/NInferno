"""Synthetic route-tune passes. Pass a host analyzer to also check the JSONL/CLI round trip."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "bench"))
import check_execution_prices as check

HOST = None
CASES = [("q4k", 4096, 4096, t) for t in (4, 9, 16, 24)]


class ExecutionPrices(unittest.TestCase):
    def grid(self, routes):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        args = SimpleNamespace(launch="graph", selected=[], routes=[], shapes=root / "grid",
                               points="4,9,16,24")
        args.shapes.write_text("q4k a16 store 4096 4096\n")
        header = "format,compute,epilogue,n,k,T,run,device,pci_device_id,"
        for i, us in enumerate((10, 20, 90)):
            sel, timed = root / f"s{i}", root / f"r{i}"
            picks = header + "asked,selected\n"
            times = header + "route,median_us,protocol,calls,samples\n"
            for case, route in zip(CASES, routes, strict=True):
                key = f"q4k,a8,store,4096,4096,{case[-1]},run{i},ad104:60sm,0x2782,"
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
        _, _, selected, measured = check.measurements(self.grid(["ran"] * 4))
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

    def test_host_round_trip(self):
        if not HOST:
            self.skipTest("pass the host analyzer path to test the CLI")
        answers = check.predict(HOST, "graph", 0x2782, CASES)
        with self.assertRaisesRegex(ValueError, "differs from the registry"):
            check.predict(HOST, "graph", 0x2782, CASES, "ad104:30sm")
        args = self.grid([a["executed"] for a in answers])
        report = json.loads(subprocess.check_output([
            sys.executable, "-B", check.__file__, "--analyzer", HOST, "--shapes", args.shapes,
            "--points", args.points, "--selected", *args.selected, "--routes", *args.routes]))
        self.assertEqual((report["passes"], report["cases"]), (3, 4))
        self.assertGreater(report["priced"]["count"], 0)


if __name__ == "__main__":
    if len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
        HOST = sys.argv.pop(1)
    unittest.main()
