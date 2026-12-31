"""tools/spec/registry_thinking.py and thinking_rounds.py: a record's thinking section over new texts
(no GPU).

    python3 tests/test_registry_thinking.py
"""
from __future__ import annotations

import contextlib
import io
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "spec"))
import registry_thinking  # noqa: E402
import thinking_rounds  # noqa: E402


def measured(config: str, family: str) -> dict:
    return {"config": config, "family": family, "prompts": 8, "tokens": 2040, "rounds": 510,
            "drafted": 2550, "accepted": 1530, "seconds": 5.1, "tok_s": 400.0,
            "acceptance": 0.6, "tokens_per_round": 4.0, "graph_kernels": 51000, "graph_rounds": 510}


class RegistryThinking(unittest.TestCase):
    def test_a_section_takes_the_runs_rounds_at_the_records_time(self):
        tune = {"key": {"gpu": "ad104:60sm"},
                "measurements": [measured("mtp:5+head", "thinking"), measured("mtp:5+head", "code"),
                                 dict(measured("plain", "thinking"), rounds=0)]}
        runs = {"mtp:5": {0: [900, 300, 1500, 600], 1: [600, 300, 1500, 300]}}
        with contextlib.redirect_stdout(io.StringIO()):
            registry_thinking.update(tune, runs, None)
        new = tune["measurements"][0]
        self.assertEqual((new["tokens"], new["rounds"], new["prompts"]), (1500, 600, 2))
        self.assertAlmostEqual(new["tokens_per_round"], 2.5)
        self.assertAlmostEqual(new["seconds"] / new["rounds"], 5.1 / 510)
        self.assertEqual(new["graph_kernels"] / new["graph_rounds"], 100)
        self.assertEqual(tune["measurements"][1], measured("mtp:5+head", "code"))
        self.assertEqual(tune["measurements"][2]["tokens"], 2040)

    def test_a_configuration_without_a_run_is_refused(self):
        tune = {"key": {"gpu": "x"}, "measurements": [measured("dflash:7+head", "thinking")]}
        with self.assertRaises(SystemExit):
            registry_thinking.update(tune, {"mtp:5": {0: [9, 3, 15, 6]}}, None)

    def test_a_quantization_picks_its_own_record(self):
        pairs = [{"target_repo": "a/M-GGUF@1f Q4_K_S"}, {"target_repo": "a/M-GGUF@1f UD-IQ2_XXS"},
                 {"target_repo": "a/M-GGUF-x@1f UD-IQ2_XXS"}]
        found = lambda *asked: registry_thinking.records_of({"pairs": pairs}, *asked)
        self.assertEqual(found("a/M-GGUF", ""), pairs[:2])
        self.assertEqual(found("a/M-GGUF@1f", "UD-IQ2_XXS"), pairs[1:2])
        self.assertEqual(found("a/M-GGUF@2e", ""), [])

    def test_chains_of_parts_add_up(self):
        part = [{"accepted": 5, "floor": 0.2, "rounds": [1, 2]},
                {"accepted": 4, "floor": 0.3, "rounds": [2, 1]}]
        self.assertEqual(registry_thinking.summed([part, part])[1],
                         {"accepted": 8, "floor": 0.3, "rounds": [4, 2]})
        self.assertIsNone(registry_thinking.summed([]))

    def test_the_same_drafts_have_no_error_between_them(self):
        a = {i: [100 + i, 40, 200, 60 + i] for i in range(20)}
        b = {i: [200 + 2 * i, 40, 200, 160 + 2 * i] for i in range(20)}
        self.assertAlmostEqual(registry_thinking.ratio_error(a, b), 0)

    def test_a_row_leaves_out_what_the_server_wrote_itself(self):
        reply = {"usage": {"completion_tokens": 126},
                 "timings": {"injected_n": 25, "draft_n": 150, "draft_n_accepted": 60}}
        self.assertEqual(thinking_rounds.row(3, reply), [3, 100, 40, 150, 60])


if __name__ == "__main__":
    unittest.main()
