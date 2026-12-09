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


def arm(kld, top1, positions=32004, p99=0.01, nll=1.7):
    return {"kld_mean": kld, "top1": top1, "positions": positions, "kld_p99": p99, "mean_nll": nll}


class Rule(unittest.TestCase):
    def test_reference_repeat_must_be_bit_identical(self):
        ref = {"mean_nll": 1.7}
        self.assertEqual(dial.judge("ref_repeat", arm(0.0, 1.0), None, ref)[0], "PASS")
        self.assertEqual(dial.judge("ref_repeat", arm(1e-9, 1.0), None, ref)[0], "FAIL")
        self.assertEqual(dial.judge("ref_repeat", arm(0.0, 0.99999), None, ref)[0], "FAIL")
        self.assertEqual(dial.judge("ref_repeat", arm(0.0, 1.0, nll=1.7000001), None, ref)[0],
                         "FAIL")

    def test_ratio_bounds(self):
        base = arm(0.004, 0.985)
        self.assertEqual(dial.judge("act_fast", arm(0.004 * 1.25, 0.985), base)[0], "PASS")
        self.assertEqual(dial.judge("act_fast", arm(0.004 * 1.26, 0.985), base)[0], "FAIL")
        self.assertEqual(dial.judge("act_fast", arm(0.004 * 0.81, 0.985), base)[0], "PASS")
        # A knob that partly stopped applying: its KLD falls.
        self.assertEqual(dial.judge("act_fast", arm(0.004 * 0.79, 0.985), base)[0], "FAIL")
        # The MMQ q8_1 bug of #1482: 7.6 x.
        self.assertEqual(dial.judge("act_fast", arm(0.0302, 0.958), base)[0], "FAIL")

    def test_top1_drop(self):
        base = arm(0.004, 0.985)
        self.assertEqual(dial.judge("act_fast", arm(0.004, 0.9821), base)[0], "PASS")
        self.assertEqual(dial.judge("act_fast", arm(0.004, 0.9815), base)[0], "FAIL")

    def test_silent_and_broken_results_fail(self):
        base = arm(0.004, 0.985)
        self.assertEqual(dial.judge("kv_int8", arm(0.0, 0.99), base)[0], "FAIL")
        self.assertEqual(dial.judge("kv_int8", arm(0.001, 1.0), base)[0], "FAIL")
        self.assertEqual(dial.judge("kv_int8", arm(float("nan"), 0.99), base)[0], "FAIL")
        self.assertEqual(dial.judge("kv_int8", arm(0.004, 0.985, p99=float("inf")), base)[0],
                         "FAIL")
        self.assertEqual(dial.judge("kv_int8", arm(0.004, 0.985, positions=31000), base)[0],
                         "FAIL")
        self.assertEqual(dial.judge("kv_int8", arm(0.001, 0.99), None)[0], "FAIL")

    def test_needles_against_the_cell(self):
        self.assertEqual(dial.judge_needle("PASS", "PASS")[0], "PASS")
        self.assertEqual(dial.judge_needle("FAIL", "PASS")[0], "FAIL")
        self.assertEqual(dial.judge_needle("SKIP", "SKIP")[0], "PASS")
        self.assertEqual(dial.judge_needle("SKIP", "PASS")[0], "FAIL")
        self.assertEqual(dial.judge_needle("PASS", None)[0], "FAIL")

    def test_identical_pairs(self):
        arms = {"act_fast": arm(0.0014, 0.98), "act_int8": arm(0.0014, 0.98),
                "kv_int8": arm(0.0005, 0.99)}
        self.assertEqual(dial.identical_pairs(arms), [["act_fast", "act_int8"]])

    def test_no_artifact_named_skips_and_a_missing_one_fails(self):
        self.assertEqual(dial.main(["--bin", "/nonexistent", "--artifact-env",
                                    "NINFERNO_TEST_ACCURACY_UNSET_FOR_TEST"]), dial.SKIP)
        missing = str(Path(tempfile.gettempdir()) / "no_such_artifact.ninferno")
        code = dial.main(["--bin", "/nonexistent", "--artifact", missing,
                          "--work", tempfile.mkdtemp()])
        self.assertEqual(code, 1)  # named: a missing file fails, with or without a GPU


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
        self.assertEqual(data["schema"], 3)
        with tempfile.TemporaryDirectory() as work:
            _, slice_sha = dial.corpus_slice(Path(work))
        scored = {a[0] for a in dial.ARMS} - {"ref_repeat"}
        needles = {name: set(fixtures) for name, _, _, fixtures in dial.NEEDLES}
        for key, cell in data["cells"].items():
            self.assertEqual(key, dial.cell_key(cell["artifact"], cell["card"]["name"]))
            self.assertRegex(cell["commit"], r"^[0-9a-f]{40}$", f"{key}: a clean commit")
            self.assertEqual(cell["corpus_slice_sha256"], slice_sha, f"{key}: today's slice")
            self.assertEqual(set(cell["arms"]), scored, key)
            self.assertEqual({n: set(v["fixtures"]) for n, v in cell["needles"].items()}, needles,
                             key)
            for name, start in cell["needles"].items():
                self.assertIsInstance(start["context"], int, f"{key} {name}")
                self.assertTrue(all(v in ("PASS", "SKIP") for v in start["fixtures"].values()), key)
            self.assertGreater(cell["free_mib"], 0, key)
            for name, values in cell["arms"].items():
                self.assertGreater(values["kld_mean"], 0, f"{key} {name}")
                self.assertLess(values["top1"], 1, f"{key} {name}")
                self.assertEqual(values["positions"], cell["reference"]["scored_tokens"],
                                 f"{key} {name}")
            for pair in cell["identical_arms"]:
                self.assertTrue(set(pair) <= scored, key)


if __name__ == "__main__":
    unittest.main()
