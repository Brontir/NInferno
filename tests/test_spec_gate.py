import contextlib
import datetime as dt
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import spec_gate  # noqa: E402

SINCE = dt.datetime(2026, 10, 20, tzinfo=dt.timezone.utc)
NEW, OLD = "2026-10-21T10:00:00Z", "2026-10-19T10:00:00Z"


def row(value, spread=None, auto=True, served="dflash", date=NEW, metric="decode", extra="",
        **fields):
    out = {"machine": {"gpu_name": "NVIDIA GeForce RTX 4090", "sm": "89", "vram_gb": 24.0,
                       "driver": "580.95.05"},
           "model": "org/m", "recipe": "org/m-GGUF --quant Q4", "kv": "auto", "sampling": "greedy",
           "metric": metric, "prompt_set": "short", "concurrency": 1, "date": date,
           "spec": served if auto else "none", "draft_tokens": 7 if auto else None,
           "flags": f"--max-context 32768 --max-concurrency 1 {extra}"
                    + ("" if auto else " --spec none"),
           "value": value, "spread": spread}
    out.update(fields)
    return out


def run_main(args, rows=None, text=None):
    """main() over a temporary bench file; returns (exit code, stdout, stderr)."""
    with tempfile.TemporaryDirectory() as d:
        bench = Path(d) / "bench.jsonl"
        if rows is not None:
            bench.write_text("\n".join(json.dumps(x) for x in rows))
        elif text is not None:
            bench.write_text(text)
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = spec_gate.main(["--bench", str(bench), *args])
        return code, out.getvalue(), err.getvalue()


class SpecGateTest(unittest.TestCase):
    def judge(self, *rows):
        return spec_gate.gate(list(rows), SINCE)

    def test_real_loss_fails(self):
        r = self.judge(row(80, [78, 82]), row(100, [98, 102], auto=False))
        self.assertEqual(r["counts"]["paired"], 1)
        self.assertEqual(r["counts"]["fail"], 1)
        self.assertEqual(r["cells"][0]["verdict"], "fail")

    def test_missing_spread_is_the_single_value(self):
        r = self.judge(row(80, metric="decode_aggregate"),
                       row(100, auto=False, metric="decode_aggregate"))
        self.assertEqual(r["counts"]["fail"], 1)

    def test_overlap_passes(self):
        r = self.judge(row(90, [85, 99]), row(100, [96, 104], auto=False))
        self.assertEqual((r["counts"]["overlap"], r["counts"]["fail"]), (1, 0))

    def test_stale_row_passes(self):
        r = self.judge(row(80, [78, 82], date=OLD), row(100, [98, 102], auto=False))
        self.assertEqual((r["counts"]["stale"], r["counts"]["fail"]), (1, 0))

    def test_commit_answer_wins_over_date(self):
        rows = [row(80, [78, 82], date=OLD, commit="abcdef1"), row(100, [98, 102], auto=False)]
        r = spec_gate.gate(rows, SINCE, newer=lambda x: True if spec_gate.row_commit(x) else None)
        self.assertEqual(r["counts"]["fail"], 1)

    def test_stale_plain_twin_is_not_a_fail(self):
        r = self.judge(row(80, [78, 82]), row(100, [98, 102], auto=False, date=OLD))
        self.assertEqual((r["counts"]["stale_plain"], r["counts"]["fail"]), (1, 0))

    def test_unknown_commit_falls_back_to_date_and_is_counted(self):
        rows = [row(80, [78, 82], commit="abcdef1"), row(100, [98, 102], auto=False)]
        r = spec_gate.gate(rows, SINCE, newer=lambda x: None)
        self.assertEqual((r["stats"]["commit_unknown"], r["counts"]["fail"]), (1, 1))

    def test_real_git_ancestry(self):
        import subprocess

        with tempfile.TemporaryDirectory() as d:
            def g(*args):
                return subprocess.run(["git", "-C", d, "-c", "user.name=t", "-c", "user.email=t@t",
                                       *args], check=True, capture_output=True,
                                      text=True).stdout.strip()

            g("init", "-q")
            commits = {}
            for name, path in (("root", "a.txt"), ("before", "a.txt"),
                               ("decision", "src/spec/x.h"), ("after", "a.txt")):
                (Path(d) / path).parent.mkdir(parents=True, exist_ok=True)
                (Path(d) / path).write_text(name)
                g("add", "-A")
                g("commit", "-q", "-m", name)
                commits[name] = g("rev-parse", "HEAD")
            cases = (("after", OLD, 1), ("before", "2030-01-01T00:00:00Z", 0))
            for name, date, fails in cases:  # the commit decides, whatever the date says
                with mock.patch.object(spec_gate, "REPO", Path(d)), \
                        mock.patch.object(spec_gate, "DECISION_FILES", ("src/spec",)):
                    plain = row(100, [98, 102], auto=False, commit=commits[name])  # one build
                    code, out, _ = run_main(["--json"], [row(80, [78, 82], date=date,
                                                             commit=commits[name]), plain])
                result = json.loads(out)
                self.assertTrue(result["since"].startswith(commits["decision"][:12]))
                self.assertEqual((code, result["counts"]["fail"]), (fails, fails), name)
                self.assertEqual(result["stats"]["commit_unknown"], 0)

    def test_memory_size_and_engine_in_the_card(self):
        small = {"gpu_name": "NVIDIA GeForce RTX 4060 Ti", "sm": "89", "vram_gb": 7.99}
        big = {"gpu_name": "NVIDIA GeForce RTX 4060 Ti", "sm": "89", "vram_gb": 15.99}
        r = self.judge(row(80, machine=small), row(100, auto=False, machine=big))
        self.assertEqual(r["counts"]["paired"], 0)
        r = self.judge(row(80, engine="ninferno"), row(100, auto=False))
        self.assertEqual(r["counts"]["paired"], 1)
        r = self.judge(row(80, engine="llama.cpp"), row(100, auto=False))
        self.assertEqual(r["counts"]["paired"], 0)

    def test_row_commit_from_commit_or_sha_version(self):
        self.assertEqual(spec_gate.row_commit({"commit": "84d92a362"}), "84d92a362")
        self.assertEqual(spec_gate.row_commit({"version": "84d92a362"}), "84d92a362")
        self.assertIsNone(spec_gate.row_commit({"version": "0.1.0"}))

    def test_plain_served_and_small_loss_pass(self):
        r = self.judge(row(80, served="none"), row(100, auto=False))
        self.assertEqual((r["counts"]["plain_served"], r["counts"]["fail"]), (1, 0))
        r = self.judge(row(98), row(100, auto=False))
        self.assertEqual((r["counts"]["pass"], r["counts"]["losses"]), (1, 0))

    def test_pairs_on_every_non_spec_flag(self):
        plain = row(100, auto=False)
        for auto in (row(80, extra="--activations exact"), row(80, kv="fp8"),
                     row(80, concurrency=4), row(80, prompt_set="long"), row(80, prompt_len=9),
                     row(80, machine={"gpu_name": "NVIDIA GeForce RTX 5090", "sm": "120"}),
                     row(80, machine={"gpu_name": "NVIDIA GeForce RTX 4090", "sm": "90"}),
                     row(80, recipe="org/m-GGUF --quant Q8")):
            r = self.judge(auto, plain)
            self.assertEqual((r["counts"]["paired"], r["counts"]["unpaired_auto"],
                              r["counts"]["unpaired_plain"]), (0, 1, 1), auto)
        # flag order and the drafter depth are not part of the key
        r = self.judge(row(80, extra="--x 1 --y 2"), row(100, auto=False, extra="--y 2 --x 1"))
        self.assertEqual(r["counts"]["paired"], 1)

    def test_card_is_gpu_name_and_sm_only(self):
        # driver, CUDA and power limit are not the cell: the rows share a key, but without a
        # common commit they are from another environment (unmatched, not unpaired)
        machine = {"gpu_name": "NVIDIA GeForce RTX 4090", "sm": "89", "vram_gb": 23.9,
                   "driver": "590.1", "cuda": "13.1", "power_limit_w": 400.0}
        plain = row(100, auto=False, version="0.1.0", warmup=1)
        auto = row(80, version="84d92a362", warmup=2, decision_fingerprint="x", machine=machine)
        r = self.judge(auto, plain)
        self.assertEqual((r["counts"]["unpaired_auto"], r["counts"]["unmatched_build_env"]), (0, 1))
        plain["commit"] = "84d92a362abc"  # the same build (a short id matches its full id)
        self.assertEqual(self.judge(auto, plain)["counts"]["paired"], 1)

    def test_twin_from_the_same_build_and_environment_first(self):
        other = {"gpu_name": "NVIDIA GeForce RTX 4090", "sm": "89", "vram_gb": 24.0,
                 "driver": "590.1"}
        newest_other = row(200, auto=False, date="2026-10-21T12:00:00Z", machine=other)
        older_same = row(100, auto=False, date="2026-10-21T09:00:00Z")
        r = self.judge(row(80, [78, 82]), newest_other, older_same)
        self.assertEqual((r["counts"]["paired"], r["cells"][0]["plain"]), (1, 100))
        r = self.judge(row(80, commit="aaaaaaa"), row(100, auto=False, commit="bbbbbbb"))
        self.assertEqual((r["counts"]["paired"], r["counts"]["unmatched_build_env"]), (0, 1))
        self.assertEqual(len(r["unmatched_build_env"]), 1)
        code, _, err = run_main(["--since-date", OLD], [row(80, commit="aaaaaaa"),
                                                        row(100, auto=False, commit="bbbbbbb")])
        self.assertEqual(code, 1)  # nothing paired
        self.assertIn("another build or environment", err)

    def test_out_tokens_in_the_key(self):
        r = self.judge(row(80, out_tokens=512), row(100, auto=False))
        self.assertEqual(r["counts"]["paired"], 1)
        r = self.judge(row(80, out_tokens=256), row(100, auto=False))
        self.assertEqual(r["counts"]["paired"], 0)

    def test_activations_flag_and_field_are_one_key(self):
        r = self.judge(row(80, extra="--activations fast"), row(100, auto=False))
        self.assertEqual(r["counts"]["paired"], 1)
        r = self.judge(row(80, activations="exact"),
                       row(100, auto=False, extra="--activations exact"))
        self.assertEqual(r["counts"]["paired"], 1)
        r = self.judge(row(80, activations="exact"), row(100, auto=False))
        self.assertEqual(r["counts"]["paired"], 0)

    def test_per_run_and_derived_fields_are_not_the_key(self):
        auto = row(80, decision_fingerprint="fp-auto", decision_manifest={"spec": "dflash:7"},
                   run_id="r1", hostname="a", started="2026-10-21T09:00:00Z", repeats=6,
                   commit="abcdef1", version="abcdef1", meta={"plan_level": 2})
        plain = row(100, auto=False, decision_fingerprint="fp-plain",
                    decision_manifest={"spec": "none"}, run_id="r2", hostname="b",
                    started="2026-10-21T09:30:00Z", repeats=1, commit="abcdef1234", version="0.1.0")
        self.assertEqual(self.judge(auto, plain)["counts"]["paired"], 1)

    def test_spec_auto_is_auto_and_forced_rows_are_excluded(self):
        plain = row(100, auto=False)
        r = self.judge(row(80, extra="--spec auto"), plain)
        self.assertEqual(r["counts"]["paired"], 1)
        for extra in ("--draft-tokens 3", "--spec-load 4:2", "--spec auto --draft-tokens=3"):
            r = self.judge(row(80, extra=extra), plain)
            self.assertEqual((r["stats"]["forced_spec"], r["counts"]["paired"]), (1, 0), extra)

    def test_prefill_and_explicit_spec_excluded(self):
        r = self.judge(row(10, metric="prefill"), row(100, auto=False, metric="prefill"),
                       row(50, extra="--spec mtp"))
        self.assertEqual(r["stats"]["prefill_excluded"], 2)
        self.assertEqual(r["stats"]["explicit_spec"], 1)
        self.assertEqual(r["counts"]["paired"], 0)

    def test_served_explicit_selection_is_explicit(self):
        # perf_refresh.py names the drafter on the server's command line and keeps the row's flags:
        # the server's own report says the drafter was named, so the row is not the auto decision.
        r = self.judge(row(80, [78, 82], served_speculation={"config": "dflash:7",
                                                              "selection": "explicit"}),
                       row(100, [98, 102], auto=False))
        self.assertEqual((r["stats"]["explicit_spec"], r["counts"]["paired"]), (1, 0))
        r = self.judge(row(80, [78, 82], served_speculation={"config": "dflash:7",
                                                              "selection": "startup"}),
                       row(100, [98, 102], auto=False))
        self.assertEqual((r["counts"]["paired"], r["counts"]["fail"]), (1, 1))
        # an explicit selection that served plain decoding is a plain twin
        self.assertEqual(spec_gate.side_of(row(100, served_speculation={"config": "plain",
                                                                         "selection": "explicit"})),
                         "plain")

    def test_newest_row_of_a_side_is_used(self):
        newer = row(120, date="2026-10-21T12:00:00Z")
        for order in ((row(80), newer), (newer, row(80))):  # the older one first, then second
            r = self.judge(*order, row(100, auto=False))
            self.assertEqual((r["stats"]["superseded"], r["counts"]["pass"]), (1, 1))

    def test_main_exit_code_and_json(self):
        rows = (row(80, [78, 82]), row(100, [98, 102], auto=False))
        code, out, _ = run_main(["--since-date", SINCE.isoformat(), "--json"], rows)
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(out)["counts"]["fail"], 1)
        self.assertEqual(run_main(["--since-date", NEW], rows)[0], 0)

    def test_nothing_paired_fails_and_unpaired_auto_warns(self):
        rows = (row(80, concurrency=4), row(100, auto=False))
        code, _, err = run_main(["--since-date", NEW], rows)
        self.assertEqual(code, 1)
        self.assertIn("no auto row pairs", err)
        self.assertIn("WARNING: 1 auto rows have no plain twin", err)
        rows = (row(99), row(100, auto=False), row(80, concurrency=4))
        code, _, err = run_main(["--since-date", NEW], rows)
        self.assertEqual(code, 0)
        self.assertIn("RTX 4090 m Q4 short C4 decode", err)

    def test_served_report_wins_over_the_label(self):
        # A row labelled plain whose server ran a drafter is judged as speculating ...
        r = self.judge(row(80, [78, 82], served="none",
                           served_speculation={"config": "dflash2:7", "selection": "profile"}),
                       row(100, [98, 102], auto=False))
        self.assertEqual((r["counts"]["fail"], r["cells"][0]["served"]), (1, "dflash2:7"))
        # ... and one labelled with a drafter whose server ran plain decoding is plain-served.
        r = self.judge(row(80, [78, 82], served_speculation={"config": "plain"}),
                       row(100, [98, 102], auto=False))
        self.assertEqual((r["counts"]["plain_served"], r["counts"]["fail"]), (1, 0))

    def test_default_threshold_is_098(self):
        r = self.judge(row(97.5, [97, 97.9]), row(100, [99, 101], auto=False))
        self.assertEqual(r["counts"]["fail"], 1)

    def test_release_blocks_stale_and_unpaired(self):
        stale = (row(80, [78, 82], date=OLD), row(100, [98, 102], auto=False))
        code, out, err = run_main(["--since-date", SINCE.isoformat(), "--json"], stale)
        self.assertEqual((code, json.loads(out)["release_blocked"]), (0, 0))
        code, out, err = run_main(["--since-date", SINCE.isoformat(), "--json", "--release"],
                                  stale)
        self.assertEqual((code, json.loads(out)["release_blocked"]), (1, 1))
        self.assertIn("RELEASE BLOCKED", err)
        unpaired = (row(99), row(100, auto=False), row(80, concurrency=4))
        self.assertEqual(run_main(["--since-date", NEW], unpaired)[0], 0)
        self.assertEqual(run_main(["--since-date", NEW, "--release"], unpaired)[0], 1)

    def test_release_blocks_a_stale_pass(self):
        # A pass measured before the decision code (either side) certifies nothing current: a lab
        # run counts it apart and passes, a release blocks until re-measured.
        for auto_date, plain_date in ((OLD, NEW), (NEW, OLD)):
            rows = (row(101, [100, 102], date=auto_date), row(100, [99, 101], auto=False,
                                                              date=plain_date))
            r = self.judge(*rows)
            self.assertEqual((r["counts"]["pass"], r["counts"]["stale_pass"]), (0, 1))
            code, out, _ = run_main(["--since-date", SINCE.isoformat(), "--json"], rows)
            self.assertEqual((code, json.loads(out)["release_blocked"]), (0, 0))
            code, out, err = run_main(["--since-date", SINCE.isoformat(), "--json", "--release"],
                                      rows)
            self.assertEqual((code, json.loads(out)["release_blocked"]), (1, 1))
            self.assertIn("stale pass 1", err)
        fresh = (row(101, [100, 102]), row(100, [99, 101], auto=False))
        r = self.judge(*fresh)
        self.assertEqual((r["counts"]["pass"], r["counts"]["stale_pass"]), (1, 0))
        self.assertEqual(run_main(["--since-date", SINCE.isoformat(), "--release"], fresh)[0], 0)

    def test_release_blocks_a_stale_exemption(self):
        # A loss excused as plain-served or overlapping on rows older than the decision code is
        # no evidence about the current decision: a lab run passes it, a release blocks.
        plain_served = (row(80, [78, 82], date=OLD, served_speculation={"config": "plain"}),
                        row(100, [98, 102], auto=False))
        overlapping = (row(97, [95, 101], date=OLD), row(100, [99, 102], auto=False))
        for rows in (plain_served, overlapping):
            r = self.judge(*rows)
            self.assertEqual((r["counts"]["stale_exempt"], r["counts"]["fail"]), (1, 0))
            self.assertEqual(run_main(["--since-date", SINCE.isoformat()], rows)[0], 0)
            code, out, err = run_main(["--since-date", SINCE.isoformat(), "--json", "--release"],
                                      rows)
            self.assertEqual((code, json.loads(out)["release_blocked"]), (1, 1))
            self.assertIn("stale exemption 1", err)
        fresh = (row(97, [95, 101]), row(100, [99, 102], auto=False))
        self.assertEqual(self.judge(*fresh)["counts"]["stale_exempt"], 0)
        self.assertEqual(run_main(["--since-date", SINCE.isoformat(), "--release"], fresh)[0], 0)

    def test_missing_or_malformed_bench_exits_2(self):
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(spec_gate.main(["--bench", "/nonexistent/bench.jsonl",
                                             "--since-date", NEW]), 2)
        self.assertEqual(run_main(["--since-date", NEW], text="{not json")[0], 2)
        self.assertEqual(run_main(["--since-date", NEW], text="[1, 2]")[0], 2)
        bad = row(80)
        del bad["value"]
        self.assertEqual(run_main(["--since-date", NEW], [bad, row(100, auto=False)])[0], 2)

    def test_shallow_clone_or_root_decision_commit_exits_2(self):
        rows = (row(99), row(100, auto=False))
        with mock.patch.object(spec_gate, "git", return_value="true"):
            code, _, err = run_main([], rows)
        self.assertEqual(code, 2)
        self.assertIn("shallow", err)

        def root_only(*args):
            if args[0] == "rev-parse":
                return "false"
            if "--format=%H" in args:
                return "a" * 40
            return "a" * 40 + " 2026-10-21T22:13:54+02:00"  # no parents: the root commit

        with mock.patch.object(spec_gate, "git", side_effect=root_only):
            code, _, err = run_main([], rows)
        self.assertEqual(code, 2)
        self.assertIn("root commit", err)


if __name__ == "__main__":
    unittest.main()
