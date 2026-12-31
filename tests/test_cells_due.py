#!/usr/bin/env python3
"""tools/audit/cells_due.py: a row of the step exam without its age, the reasons a row is old, the
draw of a release's sample, on synthetic rows; and that the committed rows have their ages."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "audit"))
import cells_due as due  # noqa: E402


def row(board, quant="Q4_K_M", **more):
    return {"host": f"h{board}", "board": f"0x{board:04x}", "repo": "org/Model-GGUF", "quant": quant,
            "build": "a5df14ed1", "date": "2026-12-31", "driver": "615.71.09",
            "ms": {"plain": {"1": 4.0}, "mtp:3": {"1": 6.0, "4": 9.0}}, **more}


class Age(unittest.TestCase):
    def test_a_row_without_its_age_is_an_error(self):
        for field in ("build", "date", "driver"):
            bad = row(1)
            del bad[field]
            with self.assertRaisesRegex(ValueError, f"steady.json: h1 Model-GGUF Q4_K_M has no {field}"):
                due.rows_of({"steady.json": {"rows": [row(2), bad]}})

    def test_what_makes_a_row_old(self):
        self.assertEqual(due.reasons(row(1), {"a5df14ed1": 0}, None), [])
        self.assertEqual(due.reasons(row(1), {"a5df14ed1": 0}, "615.71.09"), [])
        self.assertEqual(due.reasons(row(1), {"a5df14ed1": 3}, "620.10"),
                         ["3 commits to the step since a5df14ed1", "driver 615.71.09, now 620.10"])

    def test_the_committed_rows_have_their_ages(self):
        rows = due.rows_of({name: json.loads((ROOT / due.FIXTURES / name).read_text(encoding="utf-8"))
                            for name in due.FILES})
        self.assertGreater(len(rows), 0)
        for name, r in rows:
            self.assertIn(r["quant"], due.command(name, r))


class Sample(unittest.TestCase):
    ROWS = [("steady.json", row(b, q)) for b in range(8) for q in ("Q4_K_M", "Q8_0", "IQ2_XXS")]

    def test_the_version_alone_decides(self):
        one = due.sample(self.ROWS, "0.2.0")
        self.assertEqual(one, due.sample(list(reversed(self.ROWS)), "0.2.0"))
        self.assertNotEqual(one, due.sample(self.ROWS, "0.2.1"))

    def test_six_boards(self):
        self.assertEqual(len({r["board"] for _, r in due.sample(self.ROWS, "0.2.0")}), 6)

    def test_fewer_boards_than_six(self):
        few = [r for r in self.ROWS if r[1]["board"] in ("0x0001", "0x0002")]
        picked = due.sample(few, "0.2.0")
        self.assertEqual(len(picked), 6)
        self.assertEqual(len({r["board"] for _, r in picked[:2]}), 2)


if __name__ == "__main__":
    unittest.main()
