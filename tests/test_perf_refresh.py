import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "bench"))
import perf_refresh  # noqa: E402


def rows(*names):
    return [{"machine": {"gpu_name": n}} for n in names]


class GpuName(unittest.TestCase):
    ROWS = rows("NVIDIA GeForce RTX 4070 Ti", "NVIDIA GeForce RTX 4070 Ti SUPER", "NVIDIA GeForce RTX 5090")

    def test_a_unique_part_names_its_gpu(self):
        self.assertEqual(perf_refresh.gpu_name(self.ROWS, "RTX 5090"), "NVIDIA GeForce RTX 5090")
        self.assertEqual(perf_refresh.gpu_name(self.ROWS, "4070 Ti SUPER"), "NVIDIA GeForce RTX 4070 Ti SUPER")

    def test_the_full_name_wins_over_a_longer_one(self):
        self.assertEqual(perf_refresh.gpu_name(self.ROWS, "NVIDIA GeForce RTX 4070 Ti"),
                         "NVIDIA GeForce RTX 4070 Ti")

    def test_a_part_of_two_names_is_refused(self):
        with self.assertRaises(SystemExit) as e:
            perf_refresh.gpu_name(self.ROWS, "RTX 4070 Ti")
        self.assertIn("several GPUs", str(e.exception.code))

    def test_an_unknown_gpu_names_none(self):
        self.assertIsNone(perf_refresh.gpu_name(self.ROWS, "RTX 9999"))


class MergeDefaultRows(unittest.TestCase):
    """#1465: a re-measure of a row left to the default replaces the row an earlier merge relabelled."""

    def row(self, spec, depth, config, flags="--max-context 32768 --max-concurrency 8", selection="fixed", value=1.0):
        return {"machine": {"gpu_name": "G"}, "model": "M", "recipe": "R", "spec": spec, "draft_tokens": depth,
                "flags": flags, "concurrency": 8, "prompt_set": "short_chat_20req", "metric": "decode_aggregate",
                "value": value, "served_speculation": {"config": config, "selection": selection}}

    def merged(self, old, new):
        import json
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            o, n = Path(d) / "old.jsonl", Path(d) / "new.jsonl"
            o.write_text("".join(json.dumps(r) + "\n" for r in old), encoding="utf-8")
            n.write_text("".join(json.dumps(r) + "\n" for r in new), encoding="utf-8")
            perf_refresh.merge(type("A", (), {"jsonl": str(o), "new": str(n)}))
            return [json.loads(line) for line in o.read_text(encoding="utf-8").splitlines()]

    def test_relabelled_default_row_is_replaced(self):
        old = [perf_refresh.served_labels(self.row("dflash2", 7, "mtp:4+head", value=271.0))]  # merged: mtp, 4
        new = [self.row("dflash2", 7, "mtp:3+head", value=362.0)]                             # planned labels
        out = self.merged(old, new)
        self.assertEqual([r["value"] for r in out], [362.0])
        self.assertEqual((out[0]["spec"], out[0]["draft_tokens"]), ("mtp", 3))

    def test_explicit_rows_of_other_depths_stay(self):
        flags = "--max-context 32768 --max-concurrency 8 --spec mtp --draft-tokens 2"
        old = [self.row("mtp", 2, "mtp K=2", flags=flags, selection="explicit", value=5.0),
               perf_refresh.served_labels(self.row("dflash2", 7, "mtp:4+head", value=271.0))]
        out = self.merged(old, [self.row("dflash2", 7, "mtp:3+head", value=362.0)])
        self.assertEqual(sorted(r["value"] for r in out), [5.0, 362.0])


if __name__ == "__main__":
    unittest.main()
