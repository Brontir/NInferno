"""tests/fixtures/spec_load/joint_exam.json against tools/fits/round_cost/joint_exam.py.

    python3 tests/test_joint_exam_fixture.py

The exam tests/test_spec_joint_exam.cpp holds the price to is the script's output of the committed
sweeps (tests/fixtures/spec_load/lx_*.json), never numbers typed by hand: a fixture or a script
change that moves it fails here until the exam is regenerated (python
tools/fits/round_cost/joint_exam.py). Also the tail correction on a sweep of equal streams. No GPU.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "fits" / "round_cost"))
import joint_exam  # noqa: E402

FIXTURES = ROOT / "tests" / "fixtures" / "spec_load"


class JointExamFixture(unittest.TestCase):
    def test_exam_is_the_scripts(self) -> None:
        committed = json.loads((FIXTURES / "joint_exam.json").read_text(encoding="utf-8"))
        rows = [joint_exam.exam_row(json.loads(p.read_text(encoding="utf-8")))
                for p in sorted(FIXTURES.glob("lx_*.json"))]
        self.assertEqual(committed["rows"], json.loads(json.dumps(rows)))
        load_rows = [joint_exam.load_row(json.loads(p.read_text(encoding="utf-8")))
                     for p in sorted(FIXTURES.glob("load_*.json"))]
        self.assertEqual(committed["load_rows"], json.loads(json.dumps(load_rows)))

    def test_tail_rounds(self) -> None:
        self.assertEqual(joint_exam.rounds_of(3), [3, 3, 3, 3, 3, 3, 2])
        self.assertEqual(joint_exam.rounds_of(8), [8, 8, 4])
        self.assertEqual(joint_exam.rounds_of(5), [5, 5, 5, 5])

    def test_true_rates_undo_the_tail(self) -> None:
        # Streams that each decode at r(C) = 100 / C tok/s give aggregates with a tail; the solve
        # returns the rates at exactly C streams.
        rate = {C: 100.0 / (1 + 0.1 * (C - 1)) for C in (1, 2, 3, 4, 5, 6, 8)}
        agg = {}
        for C in rate:
            seconds = sum(1 / rate[a] for a in joint_exam.rounds_of(C))
            agg[C] = joint_exam.REQUESTS / seconds
        solved = joint_exam.true_rates(agg)
        for C, r in rate.items():
            self.assertAlmostEqual(solved[C], r, places=9)


if __name__ == "__main__":
    unittest.main()
