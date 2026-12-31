#!/usr/bin/env python3
"""tools/bench/same_start.py: what a start chose, read off its log, and whether two arms chose alike;
lines as a server writes them, cut to what is read."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "bench"))
import same_start as ss  # noqa: E402


def log(quant="UD-IQ2_M", kv="fp8, sliding rings fp8", tokens="71,424", chunk=1024, drafter="mtp:4"):
    return f"""04:23:09.704  INFO  model | cached artifact /hub/ninferno/c099/gemma-{quant}.gemma4.ninferno (org/x, recipe y)
04:23:12.000  INFO  weight walk | rounds of T = 1: 5.756 ms without the companion, 5.757 with it: off (it has to save 0.029)
04:23:16.421  INFO  plan | rung 97 of 206: 64,000 tokens x 1 context (64,000 KV tokens), 0 cached states, chunk 512 for 8 lanes (step context)
04:23:16.421  INFO  plan | rung 95 of 206: {tokens} tokens x 1 context ({tokens} KV tokens), 0 cached states, chunk {chunk} for 8 lanes (step context)
04:23:16.421  INFO  capacity | KV {tokens} tokens, {kv}, auto | activations fast | pages 1,116/8,928
04:23:16.421  INFO  speculation | side drafts 2x1:1,3x1:1
04:23:16.421  INFO  speculation | a chain of 1 request drafts on, to 9 drafts, while its chance is 0.72 or more
04:23:16.421  INFO  speculation | serves {drafter} (fixed) | fallback none | profile z; load bounds 2:3,5:2,9:0
04:23:16.421  INFO  context cache | 8 active + 0 (auto) cached device states
"""


class SameStart(unittest.TestCase):
    def test_what_a_start_says(self):
        self.assertEqual(ss.start_of(log()), {
            "file": "gemma-UD-IQ2_M.gemma4", "kv": "fp8, sliding rings fp8", "kv tokens": "71,424",
            "activations": "fast", "chunk": "1024", "contexts": "71,424 tokens x 1 context",
            "cached states": "0", "drafter": "mtp:4", "bounds": "2:3,5:2,9:0",
            "side drafts": "2x1:1,3x1:1",
            "chains": "1 request drafts on, to 9 drafts, while its chance is 0.72",
            "weight walk": "off"})

    def test_equal_starts_are_said_to_be_noise(self):
        text = ss.report({"before": [ss.start_of(log())] * 2, "after": [ss.start_of(log())] * 2})
        self.assertIn("SAME START", text)
        self.assertNotIn("DIFFERS", text)

    def test_what_differs_is_named(self):
        text = ss.report({"before": [ss.start_of(log())],
                          "after": [ss.start_of(log(chunk=256, drafter="dflash:7+head"))]})
        self.assertIn("DIFFERS IN: chunk, drafter", text)

    def test_an_arm_whose_starts_are_not_alike(self):
        text = ss.report({"before": [ss.start_of(log()), ss.start_of(log(tokens="74,624"))],
                          "after": [ss.start_of(log())]})
        self.assertIn("its 2 starts are not alike: kv tokens, contexts", text)

    def test_a_log_without_a_start(self):
        self.assertIn("NO START IN THE LOG", ss.report({"before": [ss.start_of("no such line")]}))


if __name__ == "__main__":
    unittest.main()
