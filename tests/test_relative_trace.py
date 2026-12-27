"""Offline checks for projection losses weighted by a model's measured calls."""

import gzip
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/bench"))
import relative_trace as trace


def key(tokens, policy="a8"):
    return ("q4k", policy, "store", 512, 2048, tokens)


def test_profile_preserves_policy_and_observed_widths(tmp_path):
    shape = dict(format="q4k", n=512, k=2048, epilogue="store")
    rows = [
        dict(shape, policy="a8", models={"model": 8, "other": 40},
             widths={"model": {"4": 0.75, "8": 0, "192": 0.25}, "other": {"8": 1}}),
        dict(shape, policy="a16", models={"model": 3}, widths={"model": {"4": 1}}),
        dict(shape, policy="a8", n=128, models={"model": 5, "other": 2},
             widths={"other": {"4": 1}}),
    ]
    path = tmp_path / "census.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    weights, unknown = trace.profile(path, "model")
    assert weights == {key(4): 6, key(192): 2, key(4, "a16"): 3}
    assert len(unknown) == 1


def test_rank_by_lost_time_and_split_menu_from_choice():
    weights = {key(8): 1, key(4): 8, key(4, "a16"): 1}
    measured = {
        key(8): {"times_us": {"chosen": 19, "peer": 16, "other": 10}, "unstable": ["peer"]},
        key(4): {"times_us": {"chosen": 102, "peer": 100, "other": 103}, "unstable": []},
    }
    answer = {"executed": "chosen", "duel": ["chosen", "peer"],
              "fit_candidates": ["chosen", "peer", "other"]}
    result = trace.summarize(weights, measured, {k: answer for k in weights})
    assert result["observed_pairs"] == 3
    assert result["coverage_pct"] == pytest.approx(90)
    assert [row["reason"] for row in result["missing"]] == ["unmeasured"]

    # Eight cheap mistakes cost more than one 90% miss. Only the latter misses
    # the fastest route even with a perfect choice inside the duel.
    ranked = result["ranked"]
    assert [r["tokens"] for r in ranked] == [4, 8]
    assert [r["loss_us"] for r in ranked] == [16, 9]
    assert [r["outside_us"] for r in ranked] == [0, 6]
    assert [r["inside_us"] for r in ranked] == [16, 3]
    scored = result["scored"]
    assert scored["pairs"] == 2
    assert scored["regret_pct"] == pytest.approx(100 * 25 / 810)
    assert scored["menu_regret_pct"] == pytest.approx(100 * 6 / 810)
    assert scored["within_3pct"] == pytest.approx(100 * 8 / 9)
    stable = result["stable"]
    assert stable["pairs"] == 1
    assert stable["regret_pct"] == pytest.approx(2)
    assert stable["menu_regret_pct"] == pytest.approx(0)
    assert stable["within_3pct"] == pytest.approx(100)


def test_missing_pairs_cannot_look_like_perfect_predictions():
    weights = {key(t): 1 for t in (1, 2, 4, 8, 192)}
    measured = {key(t): {"times_us": {"a": 2, "b": 1}, "unstable": []} for t in (1, 2, 4)}
    answer = {"executed": "a", "duel": ["a", "b"], "fit_candidates": ["a", "b"]}
    answers = {
        key(1): dict(answer, fit_candidates=["a", "b", "c"]),
        key(2): dict(answer, executed="c"),
        key(4): dict(answer, duel=["a", "c"]),
    }
    result = trace.summarize(weights, measured, answers)
    assert result["coverage_pct"] == 0
    assert {row["tokens"]: row["reason"] for row in result["missing"]} == {
        1: "incomplete_menu", 2: "untimed_choice", 4: "untimed_duel",
        8: "unmeasured", 192: "out_of_range",
    }
    assert not result["ranked"]
    for section in ("scored", "stable"):
        assert result[section]["pairs"] == 0
        for field in ("regret_pct", "menu_regret_pct", "within_3pct"):
            assert result[section][field] is None


def test_empty_profile():
    result = trace.summarize({}, {}, {})
    assert result["observed_pairs"] == 0
    assert result["scored"]["pairs"] == result["stable"]["pairs"] == 0
    assert result["missing"] == result["ranked"] == []


def test_replay_checks_board_and_build_and_exports_only_missing(tmp_path, monkeypatch, capsys):
    shape = dict(format="q4k", policy="a8", epilogue="store", n=512, k=2048)
    census = tmp_path / "census.jsonl"
    census.write_text(json.dumps(dict(shape, models={"m": 2},
                                      widths={"m": {"4": .4, "8": .3, "32": .2, "192": .1}})))
    archive = tmp_path / "races.jsonl.gz"
    digest = "1" * 64
    row = dict(query=dict(shape, tokens=4, pci_id=1), protocol="round", arch=89,
               device="one", fit_kernel_sha256=digest, times_us={"a": 8, "b": 4}, unstable=[])
    with gzip.open(archive, "wt", encoding="utf-8") as file:
        print(json.dumps(row), file=file)
    with pytest.raises(ValueError, match="PCI"):
        trace.archives([archive], 2)
    with pytest.raises(ValueError, match="duplicate"):
        trace.archives([archive, archive], 1)

    answer = dict(launch="graph", relative_fit="active", fit_arch=89, fit_kernel_sha256=digest,
                  executed="a", fit_candidates=["a", "b"])

    def run(cmd, *, input, **options):
        assert list(map(json.loads, input.splitlines())) == [
            dict(row["query"], tokens=t, relative=True, features_for=[], fit_candidates=True)
            for t in (4, 8, 32)]
        profile = dict(answer, fit_candidates=[], relative_abstain="profile")
        output = "\n".join(map(json.dumps, [answer, answer, profile]))
        return trace.subprocess.CompletedProcess(cmd, 0, stdout=output)

    monkeypatch.setattr(trace.subprocess, "run", run)
    missing = tmp_path / "missing.jsonl"
    argv = ["relative_trace", "--model", "m", "--pci-id", "1", "--census", str(census),
            "--analyzer", "host", "--races", str(archive)]
    monkeypatch.setattr(sys, "argv", [*argv, "--missing-input", str(missing)])
    trace.main()
    result = json.loads(capsys.readouterr().out)
    assert result["coverage_pct"] == pytest.approx(40)
    assert {r["tokens"]: r["reason"] for r in result["missing"]} == {
        8: "unmeasured", 32: "no_menu", 192: "out_of_range",
    }
    assert result["scored"]["regret_pct"] == result["scored"]["menu_regret_pct"] == 100
    assert json.loads(missing.read_text()) == dict(shape, tokens=8, pci_id=1)
    answer["fit_kernel_sha256"] = "2" * 64
    with pytest.raises(ValueError, match="different kernel builds"):
        trace.main()


@pytest.mark.parametrize("share", [-.2, .5, float("nan")])
def test_bad_width_distribution(tmp_path, share):
    path = tmp_path / "census.jsonl"
    row = dict(format="q8", policy="a8", epilogue="store", n=512, k=2048,
               models={"model": 1}, widths={"model": {"8": share}})
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError):
        trace.profile(path, "model")


@pytest.mark.parametrize("names", [["a"], ["a", "a"], []])
def test_bad_native_menu_is_not_a_comparison(names):
    answer = dict(executed="a", fit_candidates=names)
    race = dict(times_us={"a": 1}, unstable=[])
    with pytest.raises(ValueError, match="distinct native fit candidates"):
        trace.summarize({key(4): 1}, {key(4): race}, {key(4): answer})
