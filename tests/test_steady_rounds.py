#!/usr/bin/env python3
"""tools/bench/steady_rounds.py: the steps a server's answer reports, and prompts that differ."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "bench"))
import steady_rounds


class SteadyRoundsTest(unittest.TestCase):
    def test_a_round_is_a_step_and_so_is_a_plain_one_beside_it(self):
        reply = {
            "usage": {"completion_tokens": 512},
            "timings": {
                "predicted_ms": 2000.0, "draft_n": 600, "draft_n_accepted": 300,
                "speculation": {"rounds": 190, "plain_steps": 4, "fallback_steps": 6},
            },
        }
        answer = steady_rounds.answer_of(reply)
        self.assertEqual((answer["steps"], answer["plain"]), (200, 10))
        self.assertEqual((answer["drafted"], answer["accepted"]), (600, 300))
        self.assertEqual(answer["ms"] / answer["steps"], 10.0)

    def test_plain_decode_steps_once_a_token_after_the_prompts(self):
        for timings in ({"predicted_ms": 511.0}, {"predicted_ms": 511.0, "speculation": None}):
            answer = steady_rounds.answer_of({"usage": {"completion_tokens": 512}, "timings": timings})
            self.assertEqual((answer["steps"], answer["plain"], answer["drafted"]), (511, 0, 0))

    def test_a_neighbour_answers_from_its_first_text(self):
        def line(delta):
            return b"data: " + json.dumps({"choices": [{"delta": delta}]}).encode()

        self.assertTrue(steady_rounds.says_a_token(line({"content": "def"})))
        self.assertTrue(steady_rounds.says_a_token(line({"reasoning_content": "The"})))
        self.assertFalse(steady_rounds.says_a_token(line({"role": "assistant", "content": ""})))
        for other in (b"", b"\n", b": keep-alive", b"data: [DONE]", b'data: {"choices": []}'):
            self.assertFalse(steady_rounds.says_a_token(other))

    def test_a_run_says_how_long_tasks_waited_for_a_cpu(self):
        text = ("some avg10=1.53 avg60=0.87 avg300=0.73 total=1500000\n"
                "full avg10=0.00 avg60=0.00 avg300=0.00 total=7\n")
        self.assertEqual(steady_rounds.waited_us(text), 1500000)
        self.assertIsNone(steady_rounds.waited_us("full avg10=0.00 total=7\n"))
        with tempfile.TemporaryDirectory() as directory:
            pressure = Path(directory, "cpu")
            pressure.write_text(text)
            with mock.patch("time.monotonic", side_effect=[10.0, 20.0, 30.0]):
                watch = steady_rounds.CpuWatch(str(pressure))
                pressure.write_text(text.replace("1500000", "1800000"))
                self.assertEqual([watch.look(), watch.look()], [3.0, 0.0])
            without = steady_rounds.CpuWatch(str(Path(directory, "missing")))
            self.assertIsNone(without.look(), "a kernel that does not say it")

    def test_the_prompts_of_a_sweep_differ(self):
        prompts = [steady_rounds.prompt(turn) for turn in range(80)]
        self.assertEqual(len(set(prompts)), 80)


if __name__ == "__main__":
    unittest.main()
