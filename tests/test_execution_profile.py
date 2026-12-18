"""Reproduce the existing Ada measurements from raw inputs, without a CUDA runtime."""
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "src/core/data"
BENCH = ROOT / "tools/bench"


class ExecutionProfile(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.inputs = Path(tmp.name)
        for path in (DATA / "isa_probe/isa_probe_89.txt", DATA / "isa_probe/launch_probe_89.txt",
                     DATA / "warp_inflight/warp_inflight_89.txt",
                     BENCH / "rowprobe/runs/rowprobe_89.txt",
                     BENCH / "latload/runs/latload_ad102.txt",
                     BENCH / "lineprobe/runs/lineprobe_ad102.txt"):
            shutil.copyfile(path, self.inputs / path.name)

    def invoke(self, *args, pci="0x2684", error=None):
        result = subprocess.run([sys.executable, "-B", BENCH / "execution_profile.py",
                                 "--inputs", self.inputs, "--pci-id", pci, *args],
                                text=True, capture_output=True)
        self.assertEqual(result.returncode, 2 if error else 0, result.stderr)
        if error:
            self.assertIn(error, result.stderr)
            self.assertFalse(result.stdout)
        else:
            return json.loads(result.stdout)

    def test_existing_measurements(self):
        def table(name):
            return json.loads((DATA / name).read_text(encoding="utf-8"))

        result = self.invoke()
        self.assertEqual(result["schema"], "ninferno-lab-timing/1")
        self.assertEqual((result["pci_id"], result["chip"], result["arch"]), (0x2684, "ad102", "89"))
        isa = table("isa_facts.json")["arches"]["89"]
        rates = table("sm_rate_facts.json")["arches"]["89"]["facts"]
        dram = table("dram_latency_facts.json")["chips"]["ad102"]
        self.assertEqual(result["node"], isa["launch"]["facts"]["node_ns"]["value"])
        self.assertEqual(result["l2trip"], isa["facts"]["l2_latency_w4"]["value"])
        self.assertEqual(result["fill"], rates["warp_fill_bytes_per_clock"]["value"])
        self.assertEqual(result["l0"], rates["dram_stream_latency_ns"]["value"])
        self.assertEqual(result["bytes_per_clock_free"], rates["sm_dram_bytes_per_clock_free"]["value"])
        self.assertEqual(result["latency"], dram["rows"])
        self.assertEqual(result["visit"], dram["visit"])
        self.assertEqual(result["ceil"], 0.9499)
        self.assertNotIn("narrow", result)
        path = self.inputs / "narrow.json"
        facts = dict(cap=2.0, wf=1.019, bank=4)
        path.write_text(json.dumps(dict(facts, pci_id=0x2684, arch="89")))
        self.assertEqual(self.invoke("--narrow", path), dict(result, narrow=facts))
        path.write_text(json.dumps(dict(facts, pci_id=0x2782, arch="89")))
        self.invoke("--narrow", path, error="matching pci_id")

    def test_missing_peak_and_duplicate_fragment(self):
        path = self.inputs / "lineprobe_ad102.txt"
        lines = path.read_text().splitlines()
        peak = max((s for s in lines if s.startswith("row run512 ")),
                   key=lambda s: float(s.split()[6]))
        path.write_text("\n".join(s for s in lines if s != peak) + "\n")
        self.invoke(error="lineprobe: incomplete")
        first = next(s for s in lines if s.startswith("row frag32 4 3 1 "))
        second = next(s for s in lines if s.startswith("row frag32 8 3 1 "))
        path.write_text("\n".join(first if s == second else s for s in lines) + "\n")
        self.invoke(error="lineprobe: duplicate")

    def test_mixed_board_and_incomplete_run(self):
        self.invoke(pci="0x2782", error="does not match")
        path = self.inputs / "latload_ad102.txt"
        lines = path.read_text().splitlines()
        path.write_text("\n".join(lines[:1] + lines[2:]) + "\n")
        self.invoke(error="incomplete load levels")
        bad = lines.copy()
        bad[1] = bad[1].rsplit(" ", 1)[0] + " 0.0"
        path.write_text("\n".join(bad) + "\n")
        self.invoke(error="chase time")
        bad = lines.copy()
        bad[3] = bad[3].replace("dram_share 0.10", "dram_share 0.80")
        path.write_text("\n".join(bad) + "\n")
        self.invoke(error="inconsistent bandwidth")
        path.write_text("\n".join(lines) + "\n")
        path = self.inputs / "launch_probe_89.txt"
        path.write_text(path.read_text().replace("0000:01:00.0", "0000:02:00.0"))
        self.invoke(error="PCI address")


if __name__ == "__main__":
    unittest.main()
