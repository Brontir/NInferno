#!/usr/bin/env python3
"""tools/bench/accuracy_dial.py without a GPU: the rule, the corpus slice and the committed
baselines' shape (#1482)."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.bench import accuracy_dial as dial  # noqa: E402


def arm(kld, top1):
    return {"kld_mean": kld, "top1": top1}


class Rule(unittest.TestCase):
    def test_reference_repeat_must_be_bit_identical(self):
        self.assertEqual(dial.judge("ref_repeat", arm(0.0, 1.0), None)[0], "PASS")
        self.assertEqual(dial.judge("ref_repeat", arm(1e-9, 1.0), None)[0], "FAIL")
        self.assertEqual(dial.judge("ref_repeat", arm(0.0, 0.99999), None)[0], "FAIL")

    def test_ratio_bounds(self):
        base = arm(0.004, 0.985)
        self.assertEqual(dial.judge("act_fast", arm(0.004 * 1.25, 0.985), base)[0], "PASS")
        self.assertEqual(dial.judge("act_fast", arm(0.004 * 1.26, 0.985), base)[0], "FAIL")
        self.assertEqual(dial.judge("act_fast", arm(0.004 * 0.74, 0.985), base)[0], "WARN")
        # The MMQ q8_1 bug of #1482: 7.6 x.
        self.assertEqual(dial.judge("act_fast", arm(0.0302, 0.958), base)[0], "FAIL")

    def test_top1_drop(self):
        base = arm(0.004, 0.985)
        self.assertEqual(dial.judge("act_fast", arm(0.004, 0.9821), base)[0], "PASS")
        self.assertEqual(dial.judge("act_fast", arm(0.004, 0.9815), base)[0], "FAIL")

    def test_missing_baseline_fails(self):
        self.assertEqual(dial.judge("kv_int8", arm(0.001, 0.99), None)[0], "FAIL")


class Slice(unittest.TestCase):
    def test_slice_is_deterministic_and_loadable(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            manifest_a, sha_a = dial.corpus_slice(Path(a))
            _, sha_b = dial.corpus_slice(Path(b))
            self.assertEqual(sha_a, sha_b)
            manifest = json.loads(manifest_a.read_text(encoding="utf-8"))
            self.assertEqual(manifest["modes"]["quick"], manifest["modes"]["full"])
            self.assertEqual(len(manifest["streams"]), 4)
            for stream in manifest["streams"]:
                self.assertTrue((manifest_a.parent / stream["path"]).stat().st_size > 1000)


class Tables(unittest.TestCase):
    def test_arms_and_needles(self):
        names = [a[0] for a in dial.ARMS]
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(names[0], "ref_repeat")
        self.assertTrue(all(a[1] in dial.SETS["nightly"] for a in dial.ARMS))
        manifest = json.loads((dial.EXAMPLES / "manifest.json").read_text(encoding="utf-8"))
        cases = {c["name"] for c in manifest["cases"]}
        for _, which, _, fixtures in dial.NEEDLES:
            self.assertIn(which, dial.SETS["nightly"])
            self.assertTrue(set(fixtures) <= cases)

    def test_committed_baselines(self):
        if not dial.BASELINES.exists():
            self.skipTest("no baselines committed")
        data = json.loads(dial.BASELINES.read_text(encoding="utf-8"))
        self.assertEqual(data["schema"], 1)
        scored = {a[0] for a in dial.ARMS} - {"ref_repeat"}
        for key, cell in data["cells"].items():
            self.assertEqual(key, f"{cell['artifact']}@" + key.rsplit("@", 1)[1])
            self.assertRegex(cell["commit"], r"^[0-9a-f]{40}$", f"{key}: a clean commit")
            self.assertIn("name", cell["card"])
            self.assertEqual(set(cell["arms"]), scored, key)
            for name, values in cell["arms"].items():
                self.assertGreater(values["kld_mean"], 0, f"{key} {name}")
                self.assertLessEqual(values["top1"], 1, f"{key} {name}")


if __name__ == "__main__":
    unittest.main()
