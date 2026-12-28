from __future__ import annotations

from pathlib import Path
from argparse import Namespace
import csv
import json
import re

import pytest

from tools.bench.run_serve_corpus import (
    Fixture,
    RunSpec,
    build_result_record,
    parse_artifacts,
)
from tools.bench.run_serve_concurrency import build_points
from tools.bench import run_serve_corpus as corpus
from tools.bench.release_policy import release_route_policy
from tools.bench import run_serve_concurrency as concurrency


def test_result_record_parses_request_host_exposure() -> None:
    fixture = Fixture(
        name="fixture",
        messages=[],
        thinking=True,
        max_new=8,
        suite="test",
    )
    spec = RunSpec(
        target="qwen3_6_27b",
        model_id="qwen3.6-27b",
        artifact=Path("/tmp/model.ninferno"),
        speculative_mode="mtp3",
        speculative_backend="mtp",
        draft_tokens=3,
        sampling_mode="greedy",
        kv_dtype="fp8",
        fixture=fixture,
        seed=7,
    )
    payload = {"model": spec.model_id}
    response = {"usage": {"prompt_tokens": 10, "completion_tokens": 5}}
    event = {
        "artifact_type": "ninferno_serve_request_log",
        "schema_version": 35,
        "event": "request_done",
        "request": {
            "model": spec.model_id,
            "requested_output_tokens": 8,
            "enable_thinking": True,
            "sampling": {"seed": 7},
        },
        "result": {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "finish_reason": "output_limit",
        },
        "timings_seconds": {
            "prepare": 0.1,
            "vision": 0.0,
            "prefill": 0.2,
            "decode": 0.4,
            "total": 0.7,
        },
        "speculative": {
            "backend": "mtp",
            "rounds": 2,
            "drafted_tokens": 6,
            "accepted_tokens": 3,
            "fallback_steps": 0,
        },
        "engine_timing": {
            "queue_wait_seconds": 0.001,
            "host_exposed_seconds": {
                "engine_boundary": 0.001,
                "program_submit": 0.002,
                "program_post": 0.003,
                "engine_commit_output": 0.004,
                "engine_maintenance": 0.005,
                "total": 0.015,
            },
            "device_wait_exposed_seconds": 0.3,
            "decode": {
                "host_exposed_seconds": 0.01,
                "device_wait_exposed_seconds": 0.2,
                "rounds": 2,
            },
        },
    }

    record = build_result_record(
        spec, "measured-prefill-bindings", payload, response, event
    )
    assert record["schema_version"] == 8
    assert record["kv_dtype"] == "fp8"
    assert record["metrics"]["engine_host_exposed_ms"] == pytest.approx(15.0)
    assert record["metrics"]["decode_host_us_per_round"] == pytest.approx(5000.0)
    assert record["metrics"]["decode_device_wait_us_per_round"] == pytest.approx(
        100000.0
    )


def test_arbitrary_artifact_labels_reach_the_requested_backend(tmp_path: Path) -> None:
    artifact = tmp_path / "custom.ninferno"
    artifact.touch()
    artifacts = parse_artifacts([f"org/custom={artifact}", f"org%2Fcustom={artifact}"])
    points = build_points(
        artifacts,
        Namespace(
            mode=["dflash7", "dflash2_7"],
            suite=["decode-saturation"],
            concurrency=[1],
            sampling="greedy",
            kv_dtype="fp8",
        ),
    )
    assert [(point.target, point.speculative_backend) for point in points] == [
        ("org/custom", "dflash"),
        ("org/custom", "dflash2"),
        ("org%2Fcustom", "dflash"),
        ("org%2Fcustom", "dflash2"),
    ]
    assert all(
        point.artifact == artifact and point.model_id == point.target
        for point in points
    )
    assert len({point.key for point in points}) == len(points)
    for point in points:
        (tmp_path / f"{point.key}.json").write_text("{}", encoding="utf-8")


@pytest.mark.parametrize(
    "kv_dtype,cache_name",
    [("int8", "int8-group64"), ("fp8", "fp8-e4m3-row256"), ("fp8", "int8-row256")],
)
@pytest.mark.parametrize("concurrent", [False, True])
def test_selected_kv_reaches_server_and_is_verified(
    tmp_path, kv_dtype, cache_name, concurrent
):
    artifact = tmp_path / "model.ninferno"
    artifact.touch()
    common = [
        "--artifact",
        f"model={artifact}",
        "--output",
        str(tmp_path),
        "--mode",
        "mtp0",
        "--kv-dtype",
        kv_dtype,
    ]
    engine = {
        "device": 0,
        "max_context": 262144,
        "kv_capacity": 262144,
        "prefill_chunk": 1024,
        "kv_cache": cache_name,
        "cuda_graph": True,
        "prefix_reuse": False,
        "speculative_backend": "none",
        "speculative_draft_window": 0,
        "proposal_head": "full",
    }
    event = {
        "artifact_type": corpus.SERVER_LOG_ARTIFACT_TYPE,
        "schema_version": corpus.SERVER_LOG_SCHEMA_VERSION,
        "event": "server_start",
        "engine": engine,
        "sampling_defaults": {"greedy": False},
        "artifact": {"path": str(artifact), "prefill_signature": "bindings"},
        "server": {"public_model_id": "model"},
        "server_instance_id": "instance",
    }
    if concurrent:
        args = concurrency.parse_args(
            common + ["--suite", "decode-saturation", "--concurrency", "1"]
        )
        point = build_points([("model", artifact)], args)[0]
        command = concurrency.server_command(
            Path("serve"), point, tmp_path / "log", args
        )
        engine.update(
            kv_capacity_mode="explicit",
            max_concurrency=1,
            max_pending_requests=1,
            pending_timeout_ms=concurrency.PENDING_TIMEOUT_MS,
            log_stats_interval_ms=concurrency.STATS_INTERVAL_MS,
        )
        validate = lambda: concurrency.validate_server_start(event, point, args)
    else:
        args = corpus.parse_args(common)
        spec = RunSpec(
            "model",
            "model",
            artifact,
            "mtp0",
            "none",
            0,
            "stochastic",
            args.kv_dtype,
            Fixture("fixture", [], False, 8, "test"),
            7,
        )
        command = corpus.server_command(
            Path("serve"), spec, tmp_path / "log", args.port, args.device
        )
        validate = lambda: corpus.validate_server_start(event, spec, args.device)
    assert command[command.index("--kv-dtype") + 1] == kv_dtype
    assert command.count("--spec") == 1
    assert command[command.index("--spec") + 1] == "none"
    assert "--draft-tokens" not in command and "--lm-head-draft" not in command
    assert validate() == ("instance", "bindings")
    engine["kv_cache"] = "bf16"
    with pytest.raises(corpus.CampaignError, match="configuration mismatch"):
        validate()
    if kv_dtype == "int8":  # int8-row256 is fp8's label (the int8-coded rows), never int8's
        engine["kv_cache"] = "int8-row256"
        with pytest.raises(corpus.CampaignError, match="configuration mismatch"):
            validate()


@pytest.mark.parametrize("suite", concurrency.SUITES)
def test_compare_auto_pairs_the_same_requests(tmp_path, suite):
    argv = ["--artifact", "local=model", "--output", str(tmp_path),
            "--suite", suite, "--concurrency", "4", "--compare-auto"]
    with pytest.raises(SystemExit):
        concurrency.parse_args([*argv, "--mode", "mtp3"])
    args = concurrency.parse_args(argv)
    points = build_points([("local", tmp_path / "model")], args)
    fixtures = corpus.load_fixtures()
    reversed_args = concurrency.parse_args([*argv, "auto-first"])
    assert build_points([("local", tmp_path / "model")], reversed_args) == points[::-1]
    payloads = {}
    for point in points:
        command = concurrency.server_command(Path("serve"), point, tmp_path / "log", args)
        backend = command[command.index("--spec") + 1]
        assert "--draft-tokens" not in command and "--lm-head-draft" not in command
        jobs = concurrency.build_jobs(point, fixtures, 1024)
        payloads[backend] = [concurrency.request_payload(point, job) for job in jobs]
        if suite == "corpus-makespan":
            assert len(jobs) == 75
            assert {j.fixture.name for j in jobs} == set(corpus.generation_fixture_names())
            # C=1 writes a second summary. Plain must still use the generation fixtures.
            records = {
                (point.target, point.speculative_mode, point.sampling_mode, job.fixture.name, job.seed):
                {"prefill_signature": "weights", "kv_dtype": point.kv_dtype, "metrics": {}}
                for job in jobs
            }
            rows = corpus.build_summary_rows(
                records, [point.target], [point.speculative_mode], point.sampling_mode
            )
            assert {r["fixture"] for r in rows if r["fixture"]} == {j.fixture.name for j in jobs}
            corpus.write_summaries(rows, tmp_path)
        else:
            assert len(jobs) == 4 and all(j.max_tokens == 1024 for j in jobs)
    assert payloads["none"] == payloads["auto"]


@pytest.mark.parametrize("suite", concurrency.SUITES)
def test_compare_auto_logs_selected_depth_and_pairs_by_concurrency(tmp_path, suite):
    args = concurrency.parse_args([
        "--artifact", "custom=model", "--output", str(tmp_path),
        "--suite", suite, "--concurrency", "1", "--compare-auto",
    ])
    artifact = tmp_path / "model"
    plain, auto = build_points([("custom", artifact)], args)
    engine = {
        "max_context": args.max_context, "kv_capacity_mode": "explicit", "max_concurrency": 1,
        "max_pending_requests": 1, "pending_timeout_ms": concurrency.PENDING_TIMEOUT_MS,
        "prefill_chunk": args.prefill_chunk, "log_stats_interval_ms": concurrency.STATS_INTERVAL_MS,
        "kv_cache": "int8-group64", "cuda_graph": True, "prefix_reuse": False,
        "speculative_backend": "none", "speculative_draft_window": 0, "proposal_head": "full",
    }
    start = {
        "artifact_type": corpus.SERVER_LOG_ARTIFACT_TYPE, "schema_version": corpus.SERVER_LOG_SCHEMA_VERSION,
        "event": "server_start", "engine": engine, "sampling_defaults": {"greedy": False},
        "artifact": {"path": str(artifact), "prefill_signature": "weights"},
        "server": {"public_model_id": "custom"}, "server_instance_id": "server",
    }
    # Auto may legitimately resolve to plain.
    assert concurrency.validate_server_start(start, auto, args) == ("server", "weights")
    for backend, depth in (("auto", 3), ("unknown", 3), ("mtp", 0), ("none", 7), ("mtp", True)):
        with pytest.raises(corpus.CampaignError, match="invalid automatic"):
            bad = dict(engine, speculative_backend=backend, speculative_draft_window=depth)
            concurrency.validate_server_start(dict(start, engine=bad), auto, args)
    fixtures = corpus.load_fixtures()
    reports = []
    for point, backend, depth, seconds in [(plain, "none", 0, 6), (auto, "dflash2", 7, 3)]:
        active = dict(engine, speculative_backend=backend, speculative_draft_window=depth)
        if depth:
            active["speculative_request_depths"] = [5]
            with pytest.raises(corpus.CampaignError, match="configuration mismatch"):
                concurrency.validate_server_start(dict(start, engine=active), plain, args)
            choice = {"speculative": {"backend": backend, "draft_window": 0}}
            assert concurrency.request_choice(choice, active) == (backend, 0)
            choice["speculative"]["draft_window"] = 4
            with pytest.raises(corpus.CampaignError, match="request_done"):
                concurrency.request_choice(choice, active)
        event = dict(start, engine=active)
        concurrency.validate_server_start(event, point, args)
        job = concurrency.build_jobs(point, fixtures, 1024)[0]
        result = concurrency.ClientResult(job, 0, seconds, 9, 21, "length")
        done = {
            "event": "request_done",
            "result": {"prompt_tokens": 9, "completion_tokens": 21,
                       "computed_prefill_tokens": 9, "finish_reason": "output_limit"},
            "speculative": {"backend": backend, "draft_window": 5 if depth else 0,
                            "rounds": 0, "drafted_tokens": 0, "accepted_tokens": 0, "fallback_steps": 0},
        }
        prefill = {"event": "throughput", "interval_seconds": 1,
                   "tokens": {"computed_prefill": 9, "committed_decode": 0},
                   "decode_batch": {"rounds": 0, "row_rounds": 0}, "scheduler": {}}
        decode = {"event": "throughput", "interval_seconds": seconds - 1,
                  "tokens": {"computed_prefill": 0, "committed_decode": 20},
                  "decode_batch": {"rounds": 20, "row_rounds": 20},
                  "scheduler": {"running": 1, "decode_ready": 1, "prefilling": 0}}
        reports.append(concurrency.analyze_point(
            point, [], tmp_path / "log", event, "weights", [done, prefill, decode], [result], 0, seconds
        ))
    concurrency.add_speedups(reports[::-1])
    concurrency.write_summaries(reports, tmp_path)
    assert reports[1]["totals"]["request_windows"] == {"dflash2:5": 1}
    assert reports[1]["speedup_vs_c1"] == 1
    assert reports[1]["speedup_vs_plain"] == (2.5 if suite == "decode-saturation" else 2)
    with (tmp_path / "summary.csv").open(encoding="utf-8") as handle:
        row = list(csv.DictReader(handle))[1]
    assert (row["speculative_mode"], row["speculative_backend"], row["draft_tokens"]) == (
        "auto", "dflash2", "7"
    )
    reports[1]["requests"][0]["seed"] += 1
    with pytest.raises(corpus.CampaignError, match="matching plain workload"):
        concurrency.add_speedups(reports)


def test_resume_rejects_different_kv_dtype(tmp_path):
    spec = RunSpec(
        "model",
        "model",
        tmp_path / "model.ninferno",
        "mtp0",
        "none",
        0,
        "stochastic",
        "fp8",
        Fixture("fixture", [], False, 8, "test"),
        7,
    )
    record = {
        "artifact_type": corpus.RUN_ARTIFACT_TYPE,
        "schema_version": corpus.RUN_SCHEMA_VERSION,
        "target": spec.target,
        "speculative_mode": spec.speculative_mode,
        "sampling_mode": spec.sampling_mode,
        "fixture": spec.fixture.name,
        "seed": spec.seed,
        "artifact_path": str(spec.artifact),
        "kv_dtype": "int8",
    }
    path = tmp_path / "run.jsonl"
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    with pytest.raises(corpus.CampaignError, match="KV dtype differs"):
        corpus.load_existing_records(path, {spec.key: spec})


@pytest.mark.parametrize("concurrent", [False, True])
def test_route_pins_reach_server_and_bind_the_campaign(tmp_path, concurrent):
    artifact = tmp_path / "model.ninferno"
    artifact.touch()
    common = [
        "--artifact",
        f"model={artifact}",
        "--output",
        str(tmp_path),
        "--mode",
        "mtp0",
        "--prefill-route",
        "mmq",
        "--decode-route",
        "vec",
    ]
    if concurrent:
        args = concurrency.parse_args(
            common + ["--suite", "decode-saturation", "--concurrency", "1"]
        )
        point = build_points([("model", artifact)], args)[0]
        command = concurrency.server_command(Path("serve"), point, tmp_path / "log", args)
    else:
        args = corpus.parse_args(common)
        spec = RunSpec(
            "model", "model", artifact, "mtp0", "none", 0, "stochastic", args.kv_dtype,
            Fixture("fixture", [], False, 8, "test"), 7,
        )
        command = corpus.server_command(
            Path("serve"), spec, tmp_path / "log", args.port, args.device,
            corpus.route_pins_of(args),
        )
    pins = corpus.route_pins_of(args)
    release = release_route_policy()
    assert pins == {"prefill_route": "mmq", "decode_route": "vec", "moe_path": "auto",
                    "route_policy": release}
    assert command[command.index("--prefill-route") + 1] == "mmq"
    assert command[command.index("--decode-route") + 1] == "vec"
    assert "--moe-path" not in command
    assert "--route-policy" not in command  # the release's is never passed
    event = {"engine": {"maintainer": {"prefill_route": "mmq", "decode_route": "vec",
                                       "moe_path": "auto", "route_policy": release}}}
    corpus.require_route_pins(event, pins)
    # A start that names no policy runs the engine's, whatever it is: the campaign's default
    # is read from the engine, and every other policy is an arm that passes its flag.
    assert f'{{"route_policy", "{release}"}}' in (
        Path(corpus.__file__).parents[2] / "src/runtime/engine/decision_fingerprint.cpp"
    ).read_text(encoding="utf-8")
    for arm in set(corpus.ROUTE_PINS["route_policy"][1]) - {release}:
        assert corpus.route_pin_flags({"route_policy": arm}) == ["--route-policy", arm]
        with pytest.raises(corpus.CampaignError, match="route pins"):
            corpus.require_route_pins(event, {**pins, "route_policy": arm})
    event["engine"]["maintainer"]["decode_route"] = "auto"
    with pytest.raises(corpus.CampaignError, match="route pins"):
        corpus.require_route_pins(event, pins)
    corpus.bind_route_pins(tmp_path, pins)
    corpus.bind_route_pins(tmp_path, pins)
    with pytest.raises(corpus.CampaignError, match="another --output"):
        corpus.bind_route_pins(tmp_path, {**pins, "decode_route": "auto"})
    # A campaign from before the marker is refused, whatever the pins: no fallback (AGENTS.md).
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    (legacy / "run.jsonl").write_text("{}\n", encoding="utf-8")
    for asked in (pins, {}, {"route_policy": "legacy"}):
        with pytest.raises(corpus.CampaignError, match="before route pins were recorded"):
            corpus.bind_route_pins(legacy, asked)
    # A marker without every pin (written before the route policy) is refused too.
    partial = tmp_path / "partial"
    partial.mkdir()
    (partial / "route_pins.json").write_text(json.dumps(
        {"prefill_route": "auto", "decode_route": "auto", "moe_path": "auto"}) + "\n",
        encoding="utf-8")
    with pytest.raises(corpus.CampaignError, match="records no"):
        corpus.bind_route_pins(partial, {})
    # The marker holds every pin (absent ones at the release's value), so it reads back as written.
    fresh = tmp_path / "fresh"
    corpus.bind_route_pins(fresh, {"route_policy": "legacy"})
    assert json.loads((fresh / "route_pins.json").read_text(encoding="utf-8")) == {
        "prefill_route": "auto", "decode_route": "auto", "moe_path": "auto", "route_policy": "legacy"}
    corpus.bind_route_pins(fresh, {"route_policy": "legacy"})
    # --route-policy legacy (#614 F1, F2) is passed, checked in server_start, and keeps its
    # campaign apart; a server that reports no route_policy predates F1 and is refused.
    old = {**pins, "route_policy": "legacy"}
    assert corpus.route_pin_flags(old)[-2:] == ["--route-policy", "legacy"]
    unreported = {"engine": {"maintainer": {"prefill_route": "mmq", "decode_route": "vec",
                                            "moe_path": "auto"}}}
    for asked in (pins, old):
        with pytest.raises(corpus.CampaignError, match="reports no route pins"):
            corpus.require_route_pins(unreported, asked)
    with pytest.raises(corpus.CampaignError, match="another --output"):
        corpus.bind_route_pins(tmp_path, old)


def test_server_log_schema_matches_the_server() -> None:
    # The corpus runner refuses a log whose schema it does not expect; the server's version lives in
    # src/serve/request_log.h. A bump there without one here made every real log fail to parse
    # (#687 moved the server to 34, the runner stayed at 33).
    header = (Path(__file__).resolve().parents[1] / "src/serve/request_log.h").read_text()
    m = re.search(r"kRequestLogSchemaVersion\s*=\s*(\d+);", header)
    assert m, "kRequestLogSchemaVersion not found in src/serve/request_log.h"
    assert corpus.SERVER_LOG_SCHEMA_VERSION == int(m.group(1))
