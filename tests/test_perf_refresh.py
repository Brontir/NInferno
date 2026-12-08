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

    def test_explicit_row_without_spec_flag_stays(self):
        # planned without --default-spec: --spec on the command line only, the server reports "explicit"
        old = [self.row("dflash", 7, "dflash K=7", selection="explicit", value=5.0)]
        out = self.merged(old, [self.row("mtp", 3, "dflash:3", value=6.0)])  # same setting, other labels
        self.assertEqual(sorted(r["value"] for r in out), [5.0, 6.0])

    def test_row_without_served_speculation_stays(self):
        old = [self.row("none", None, None, value=5.0)]
        old[0].pop("served_speculation")
        out = self.merged(old, [self.row("dflash", 7, "dflash:3", value=6.0)])
        self.assertEqual(sorted(r["value"] for r in out), [5.0, 6.0])

    def test_relabelled_plain_row_is_replaced(self):
        old = [perf_refresh.served_labels(self.row("dflash2", 7, "plain", value=271.0))]  # merged: none
        out = self.merged(old, [self.row("dflash2", 7, "mtp:3+head", value=362.0)])
        self.assertEqual([r["value"] for r in out], [362.0])

    def test_two_runs_of_one_setting_in_a_file_add_one_row(self):
        new = [self.row("dflash2", 7, "mtp:4+head", value=1.0), self.row("dflash2", 5, "mtp:3+head", value=2.0)]
        self.assertEqual([r["value"] for r in self.merged([], new)], [2.0])

    def test_counts(self):
        import contextlib
        import io
        old = [perf_refresh.served_labels(self.row("dflash2", 7, "mtp:4+head", value=1.0)),
               self.row("dflash2", 7, "mtp:4+head", value=2.0)]  # relabelled and still planned-labelled
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.merged(old, [self.row("dflash2", 7, "mtp:3+head", value=3.0)])
        self.assertIn("2 old rows dropped, 1 rows added, 1 rows", buf.getvalue())


class Dedup(unittest.TestCase):
    row = MergeDefaultRows.row

    def test_the_newest_row_of_a_setting_stays(self):
        import json
        import tempfile
        a = dict(perf_refresh.served_labels(self.row("dflash", 7, "dflash:7", value=912.0)), date="2026-12-04T10:00Z")
        b = dict(perf_refresh.served_labels(self.row("dflash", 7, "dflash:3+head", value=905.0)), date="2026-12-07T10:00Z")
        e = self.row("dflash", 7, "dflash K=7", flags="--max-context 32768 --max-concurrency 8 --spec dflash "
                     "--draft-tokens 7", selection="explicit", value=5.0)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "b.jsonl"
            p.write_text("".join(json.dumps(r) + "\n" for r in (b, a, e)), encoding="utf-8")
            perf_refresh.dedup(type("A", (), {"jsonl": str(p)}))
            out = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(sorted(r["value"] for r in out), [5.0, 905.0])


if __name__ == "__main__":
    unittest.main()
