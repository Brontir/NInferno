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


def records(tmp_path, name, projections, graph_ids):
    folder = tmp_path / name
    folder.mkdir()
    p, g = folder / "projections", folder / "graphs"
    p.write_text("\n".join(projections))
    g.write_text("".join(f"{i + 1} {graph}\n" for i, graph in enumerate(graph_ids)))
    return p, g


def launch(graph, route, lanes=1, t=4, suffix=""):
    return f"capture.{graph}.generic.q4k.a8.store.decode.l{lanes}{suffix} {route} {t} 512 2048"


def captured(loads, weights=None, unstable=()):
    race = dict(times_us={"slow": 8, "fast": 4}, unstable=unstable)
    # This host's duel is incomplete. An observed launch needs only the validated race menu.
    answer = dict(executed="slow", duel=["absent"], fit_candidates=["slow", "fast"])
    return trace.captured(loads, weights or {key(4): 8}, {key(4): race}, {key(4): answer})


def test_replayed_decisions_are_local_to_a_load(tmp_path):
    a = records(tmp_path, "a", [
        launch(1, "slow"), launch(1, "slow"), launch(2, "fast", lanes=2, suffix=".table"),
        launch(1, "other", t=12), launch(9, "fast"),
        launch(1, "fast").replace("decode", "prefill"),
        "generic.q4k.a8.store.decode.l1 fast 4 512 2048",
    ], [1] * 9 + [2])
    b = records(tmp_path, "b", [launch(1, "fast", lanes=4)], [1])
    report = captured([a, b], {key(4): 8, key(8): 2})
    # Equal loads, then replay frequencies within a load. ID 1 is reused by each process.
    actual = {(r["load"], r["lanes"], r["chosen"]): r["weight"] for r in report["ranked"]}
    assert actual == pytest.approx({(1, 1, "slow"): 3.6, (1, 2, "fast"): .4, (2, 4, "fast"): 4})
    assert report["outside_profile"] == [trace.query(key(12))]
    assert report["missing_by_reason"] == {"not_replayed": 2}
    assert report["coverage_pct"] == pytest.approx(80)
    assert report["scored"]["regret_pct"] == pytest.approx(45)
    assert report["scored"]["within_3pct"] == pytest.approx(55)
    assert "menu_regret_pct" not in report["scored"]


def test_unpriced_observations_keep_their_weight(tmp_path):
    a = records(tmp_path, "a", [
        launch(1, "slow"), launch(1, "fast"), launch(2, "slow", suffix=".pair.table"),
        launch(3, "new"), launch(4, "fast"), launch(5, "fast", lanes=0),
    ], [1, 2, 3, 4, 5, 6])
    report = captured([a], {key(4): 5}, unstable=["slow"])
    assert report["loads"][0]["without_generic"] == 1
    assert report["coverage_pct"] == pytest.approx(20)
    assert report["missing_by_reason"] == pytest.approx({
        "ambiguous_capture": 1, "paired_launch": 1, "untimed_capture": 1, "unknown_lanes": 1,
    })
    assert report["scored"]["weight"] + report["missing_weight"] == pytest.approx(5)
    assert report["stable"]["weight"] == 0
    assert report["stable"]["regret_pct"] is None
    race = dict(times_us={"fast": 4}, unstable=[])
    host = dict(executed="fast", fit_candidates=["slow", "fast"])
    incomplete = trace.captured([a], {key(4): 5}, {key(4): race}, {key(4): host})
    assert incomplete["coverage_pct"] == 0
    assert incomplete["missing_by_reason"]["incomplete_menu"] == pytest.approx(2)


def test_compare_only_common_scored_load_lane_and_width_mass(tmp_path):
    a = records(tmp_path, "a", [launch(1, "slow"), launch(2, "fast", lanes=4)], [1, 1, 1, 2])
    b = records(tmp_path, "b", [launch(8, "fast"), launch(9, "slow", lanes=2)], [8, 9, 9, 9])
    before, after = captured([a]), captured([b])
    assert before["scored"] == after["scored"]
    common = trace.compare_captures(before, after)
    assert common["weight"] == 2
    assert common["before_only_weight"] == common["after_only_weight"] == 6
    assert common["coverage_pct"] == 25
    assert common["scored"]["saved_us"] == 8
    assert common["scored"]["saved_pct"] == 50
    assert common["scored"]["before"]["regret_pct"] == 100
    assert common["scored"]["after"]["regret_pct"] == 0
    assert common["changes"][0]["lanes"] == 1
    assert trace.compare_captures(after, before)["scored"]["saved_pct"] == -100

    c = records(tmp_path, "c", [launch(1, "slow", lanes=3)], [1])
    no_overlap = trace.compare_captures(captured([a, c]), captured([c, a]))
    assert no_overlap["coverage_pct"] == 0
    assert no_overlap["scored"]["saved_us"] is no_overlap["scored"]["saved_pct"] is None


def test_within_cell_route_frequencies_and_stable_slice(tmp_path):
    a = records(tmp_path, "a", [launch(1, "slow"), launch(2, "fast")], [1, 1, 1, 2])
    b = records(tmp_path, "b", [launch(3, "fast")], [3])
    before, after = (captured([arm], unstable=["slow"]) for arm in (a, b))
    common = trace.compare_captures(before, after)
    assert common["changes"][0]["before"] == {"slow": .75, "fast": .25}
    assert common["scored"]["before"]["within_3pct"] == 25
    assert common["scored"]["saved_us"] == 24
    assert common["stable"]["saved_pct"] is None
    assert not trace.compare_captures(before, before)["changes"]


def test_capture_cli_separates_host_from_executed(tmp_path, monkeypatch, capsys):
    census = tmp_path / "census"
    shape = dict(format="q4k", policy="a8", epilogue="store", n=512, k=2048)
    census.write_text(json.dumps(dict(shape, models={"m": 1}, widths={"m": {"4": 1}})))
    archive = tmp_path / "races.gz"
    digest = "1" * 64
    row = dict(query=dict(shape, tokens=4, pci_id=1), protocol="round", arch=89,
               device="one", fit_kernel_sha256=digest, times_us={"slow": 8, "fast": 4}, unstable=[])
    with gzip.open(archive, "wt", encoding="utf-8") as file:
        print(json.dumps(row), file=file)
    a = records(tmp_path, "a", [launch(1, "fast")], [1])
    b = records(tmp_path, "b", [launch(1, "slow")], [1])
    answer = dict(launch="graph", relative_fit="active", fit_arch=89, fit_kernel_sha256=digest,
                  executed="slow", fit_candidates=["slow", "fast"], duel=["fast"])
    monkeypatch.setattr(trace.subprocess, "run", lambda cmd, **kw: trace.subprocess.CompletedProcess(
        cmd, 0, stdout=json.dumps(answer)))
    argv = ["relative_trace", "--model", "m", "--pci-id", "1", "--census", str(census),
            "--analyzer", "host", "--races", str(archive)]
    monkeypatch.setattr(sys, "argv", [*argv, "--capture", *map(str, a), "--compare", *map(str, b)])
    trace.main()
    result = json.loads(capsys.readouterr().out)
    assert result["host"]["scored"]["regret_pct"] == 100
    assert result["host"]["scored"]["menu_regret_pct"] == 0
    assert result["captured"]["before"]["scored"]["regret_pct"] == 0
    assert result["captured"]["common"]["scored"]["saved_pct"] == -100
    monkeypatch.setattr(sys, "argv", [*argv, "--compare", *map(str, b)])
    with pytest.raises(SystemExit):
        trace.main()


def test_nonpositive_graph_id_rejected(tmp_path):
    a = records(tmp_path, "a", [launch(1, "fast")], [0])
    with pytest.raises(ValueError, match="invalid replay"):
        captured([a])
