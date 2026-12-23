"""Black-box checks for route-analyzer --execution. No GPU or installed packages."""
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

# A weight with K of one superblock: the ring tile, which takes a verify of the others from five
# tokens on, does not read it, and the analyzer has no price for the tile.
PRICED = dict(format="q4k", n=4096, k=256)


def run(rows, launch="graph", error=False):
    lines = "\n".join(s if isinstance(s, str) else json.dumps(s) for s in rows)
    result = subprocess.run([sys.argv[1], "route-analyzer", "--execution", "--launch", launch],
                            input=lines + "\n", text=True, capture_output=True)
    assert result.returncode == (2 if error else 0), (result.stderr, result.stdout[:1000])
    answers = [json.loads(s) for s in result.stdout.splitlines()]
    assert len(answers) == len(rows)
    return answers


def registry():
    # Hide the product id from the class builder. The physical numbers still come from
    # the registry. This checks coverage and sensitivity, not prediction accuracy.
    path = Path(__file__).resolve().parents[1] / "src/core/data/gpu_facts.json"
    boards = json.loads(path.read_text(encoding="utf-8"))["gpus"]
    shape = dict(PRICED, tokens=24, lanes=4)
    named = [dict(shape, pci_id=int(b["id"], 16)) for b in boards]
    hidden = [dict(shape, cc=b["cc"], sms=b["sms"], driver=dict(
        sm_clock_khz=round((b.get("boost_min_mhz") or b["boost_mhz"]) * 1000),
        memory_clock_khz=round(b["gbps"] * 500000), memory_bus_bits=b["bus_bits"],
        l2_bytes=round(b.get("l2_mib", 0) * 1048576))) for b in boards]
    known, masked = run(named), run(hidden)
    priced = 0
    for b, a, m in zip(boards, known, masked):
        assert m["facts"] == "extrapolated" and not m["chip_from_pci"]
        for answer in (a, m):
            assert answer["cold_weight_ns"] > 0
            ns = answer["ns"]
            if ns is None:
                assert answer["source"] == "unavailable" and answer["reason"]
            else:
                assert ns > 0 and math.isfinite(ns) and answer["executed"]
                assert answer["source"] in ("analyzer", "selector")
                assert answer["snapshot"]
        if a["ns"] and m["ns"]:
            priced += 1
            assert m["latency_transferred"]
        if b.get("mma_slow"):
            assert a["ns"] is None, b
    assert priced > 0
    print(f"PCI masked: {priced}/{len(boards)} paired prices, "
          f"{sum(a['executed'] == m['executed'] for a, m in zip(known, masked))} equal routes")


def resource_checks(q, tile, full, future):
    shape = dict(threads=128, registers=32)
    stage = dict(ctas=61, fp32_fma=610000, resources=shape)
    opt_in = dict(shape, dynamic_shared_bytes=65536, dynamic_shared_opt_in=True)
    limits = [dict(shape, threads=1025), dict(shape, registers=256),
              dict(threads=1024, registers=128), dict(shape, static_shared_bytes=2**64 - 1),
              dict(shape, dynamic_shared_bytes=65536)]
    trial, known, invalid, missing, lent, slow, masked = run([
        dict(q, prototype=dict(tile, resources=shape)),
        dict(pci_id=q["pci_id"], work=[stage, dict(stage, resources=opt_in),
                                       dict(dram_bytes=504000, resources=shape)]),
        dict(pci_id=q["pci_id"], work=[dict(stage, resources=s) for s in limits] + [stage]),
        dict(future, work=[dict(ctas=61, dram_bytes=64, resources=shape)]),
        dict(cc=90, sms=100, driver=dict(sm_clock_khz=1800000), work=[dict(s8_ops=128)]),
        dict(pci_id=0x1F09, work=[dict(fp32_fma=32, s8_ops=128)]),
        dict(cc=89, sms=60, driver=dict(sm_clock_khz=2610000),
             work=[dict(stage, dram_bytes=1), dict(s8_ops=0, fp32_fma=1)])])
    prototype = trial.pop("prototype")
    assert trial == full and prototype["geometry"]["ctas"] == prototype["ctas"]
    assert prototype["geometry"]["status"] == "fits" and not prototype["missing_rates"]
    assert known["cc"] == 89 and known["sms"] == 60 and known["reference_clock_khz"] > 0
    assert math.isclose(known["dram_gbps"], 504) and known["ns"] is None
    first, second, ample = known["work"]
    g = first["geometry"]
    assert g["sm_rounds"] == 2 and g["last_round_ctas"] == 1
    assert g["waves"] == 1 and g["wave_capacity"] == 720 and g["last_wave_ctas"] == 61
    assert math.isclose(g["last_wave_fill"], 61 / 720)
    assert second["geometry"]["waves"] == 2 and second["geometry"]["last_wave_ctas"] == 1
    assert first["ideal_ns"] == second["ideal_ns"] > 0
    assert ample["geometry"]["waves"] is None and ample["geometry"]["wave_capacity"] == 720
    assert invalid["ideal_ns"] is None and invalid["work"][-1] == first
    for rejected in invalid["work"][:-1]:
        assert rejected["geometry"]["status"] == "exceeds_limits"
        assert rejected["geometry"]["reason"] and rejected["fp32_ns"] > 0
        assert rejected["ideal_ns"] is None and rejected["limiting"] is None
    no_limits, = missing["work"]
    assert no_limits["dram_ns"] > 0 and no_limits["ideal_ns"] is None
    assert no_limits["geometry"]["status"] == "unknown"
    assert no_limits["geometry"]["reason"] == "unlisted_architecture"
    assert lent["work"][0]["missing_rates"] == {"s8": "lent_generation"}
    assert slow["work"][0]["missing_rates"] == {"s8": "mma_slow"}
    assert slow["work"][0]["fp32_ns"] > 0 and slow["ideal_ns"] is None
    assert not masked["chip_from_pci"] and masked["dram_gbps"] is None
    partial, zero = masked["work"]
    assert partial["geometry"] == g and partial["missing_rates"] == {"dram": "missing_bandwidth"}
    assert partial["fp32_ns"] > 0 and partial["ideal_ns"] is None
    assert not zero["missing_rates"] and zero["ideal_ns"] > 0

    bad = [None, {}, dict(threads=64), dict(shape, registers=0), dict(shape, threads=-1),
           dict(shape, dynamic_shared_bytes=0.1), dict(shape, dynamic_shared_opt_in=1),
           dict(shape, typo=1)]
    rows = [dict(q, prototype=dict(tile, resources=s)) for s in bad]
    rows += [dict(pci_id=q["pci_id"], work=[dict(stage, resources=s)]) for s in bad]
    rows.append(dict(pci_id=q["pci_id"], work=[dict(stage, ctas=0)]))
    answers = run(rows + [q], error=True)
    assert all(a.get("error") for a in answers[:-1]) and answers[-1] == full


def compare_routes(q):
    standalone = dict(q, lanes=0)
    original, graph, no_space, exact, prefill, parent, future = run([
        standalone, dict(standalone, compare=True),
        dict(standalone, compare=True, workspace_bytes=0),
        dict(standalone, compare=True, policy="a16"),
        dict(standalone, compare=True, prefill=True),
        dict(standalone, compare=True, parent_rows=q["n"] * 2),
        dict(standalone, compare=True, pci_id=0, cc=990, sms=42)])
    stream, = run([dict(standalone, compare=True)], "stream")
    for answer in (graph, no_space, exact, prefill, parent, stream, future):
        report = answer["comparison"]
        rows = report["candidates"]
        assert len({r["route"] for r in rows}) == len(rows)
        priced = [r for r in rows if r["ns"] is not None]
        assert report["priced"] == len(priced)
        if not priced:
            assert report["minimum_ns"] is None and report["minimum_route"] is None
            continue
        assert all(r["ns"] > 0 and r["route"] == r["executed"] for r in priced)
        assert all(r.get("reason") for r in rows if r["ns"] is None)
        assert (report["minimum_ns"], report["minimum_route"]) == min(
            (r["ns"], r["route"]) for r in priced)
        selected, = [r for r in rows if r["route"] == answer["executed"]]
        assert selected["ns"] == answer["ns"] and selected["source"] == answer["source"]
        if answer is prefill:
            assert all(r["same_summation"] for r in priced)
        else:
            assert selected["same_summation"] is True
            assert all(r["same_summation"] is None for r in priced if r is not selected)
        if answer is stream:
            assert all(r["source"] == "analyzer" for r in priced)

    def candidate(answer, name):
        return next(r for r in answer["comparison"]["candidates"] if r["route"] == name)

    tile = "w4a8.32x128"
    assert candidate(no_space, tile)["reason"] == "demoted"
    assert candidate(no_space, tile)["ns"] is None
    assert candidate(exact, "ggml_mmq")["reason"] == "not_admitted"
    assert "residency" not in candidate(parent, tile)
    assert not future["comparison"]["candidates"] and future["reason"] == "unlisted_architecture"
    for answer in (graph, stream):
        row = candidate(answer, tile)
        # A separate diagnostic can cover a stream even when the normal price is missing.
        estimate = row["residency"]
        assert estimate["ctas"] == 32 and estimate["tail_ctas"] == 32
        assert math.isclose(estimate["ns"], estimate["tail"]["ns"] + estimate["quant_ns"]
                            + estimate["launch_ns"] + estimate["output_ns"])
    assert candidate(stream, tile)["ns"] is None
    graph.pop("comparison")
    assert graph == original
    assert "error" in run([dict(q, compare="yes")], error=True)[0]


def lab_timing():
    q = dict(PRICED, pci_id=0x20B0, tokens=24, compare=True)
    missing, = run([q])
    assert missing["reason"] == "missing_timing_facts"
    bench = Path(__file__).resolve().parents[1] / "tools/bench"
    timing = json.loads(subprocess.check_output([
        sys.executable, "-B", bench / "execution_profile.py", "--pci-id", "0x20b0",
        "--inputs", bench / "data/execution/ga100-20b0"]))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "profile.json"

        def evaluate(data, rows, valid=True, flag=True):
            path.write_text(json.dumps(data), encoding="utf-8")
            args = [sys.argv[1], "route-analyzer", "--launch", "graph", "--lab-timing", path]
            if flag:
                args.append("--execution")
            result = subprocess.run(args, text=True, capture_output=True,
                                    input="".join(json.dumps(row) + "\n" for row in rows))
            assert result.returncode == (0 if valid else 2), (result.stderr, result.stdout[:200])
            return [json.loads(line) for line in result.stdout.splitlines()]

        answer, narrow = evaluate(timing, [q, dict(q, tokens=4)])
        assert answer["timing_source"] == "lab" and not answer["narrow_load_facts"]
        assert answer["ns"] > 0 and answer["source"] == "analyzer"
        assert answer["executed"] == missing["executed"]
        assert not any(c["ns"] for c in narrow["comparison"]["candidates"]
                       if c["route"].startswith(("ggml_vec", "r8.")))
        # A lab run on one board may not fill in missing facts on another or change its selector.
        bad, sliced, overrides, again = evaluate(timing, [
            dict(q, pci_id=0x2782), dict(q, sms=54), dict(q, driver={}), q], valid=False)
        assert all("error" in row for row in (bad, sliced, overrides))
        assert again == answer
        assert not evaluate(timing, [q], valid=False, flag=False)
        for change in (dict(arch="89"), dict(ceil=1.1), dict(fill=0), dict(chip="ad102"),
                       dict(floor=[[1, 700], [1, 900]]), dict(latency=[[0, 440], [1.01, 450]]),
                       dict(visit=[[32, 0.9]]), dict(narrow=dict(bank=0, cap=2, wf=1)),
                       dict(node=None), dict(schema="unrecognized"), dict(extra=1)):
            assert not evaluate(dict(timing, **change), [q], valid=False)
    assert run([q])[0] == missing


def finite_launch():
    rows = [dict(PRICED, pci_id=0x2782, epilogue="store", tokens=24),
            dict(pci_id=0x2782, format="q6k", n=248320, k=1024, tokens=8, policy="a16"),
            dict(pci_id=0x2782, format="q4k", n=512, k=1024, tokens=1),
            dict(cc=990, sms=42, format="q4k", n=4096, k=4096, tokens=4)]
    for mode in ("graph", "stream"):
        req = [dict(row, compare=True) for row in rows]
        baseline = run(req, mode)
        assert run([dict(r, finite_launch=False) for r in req], mode) == baseline
        trial = run([dict(r, finite_launch=True) for r in req], mode)
        alone = run([dict(r, finite_launch=True) for r in rows], mode)
        for i, answer in enumerate(trial):
            estimate = answer.pop("finite_launch_ns")
            assert estimate == alone[i]["finite_launch_ns"]
            price = answer.pop("forecast_ns")
            method = answer.pop("forecast_method")
            fit = answer.pop("transfer", None)
            assert price == alone[i]["forecast_ns"] and method == alone[i]["forecast_method"]
            assert (price is None) == (method == "unavailable")
            assert (fit is not None) == (method == "transfer")
            if fit is not None:
                assert len(fit["inputs"]) == 42 and all(math.isfinite(x) for x in fit["inputs"])
                assert 1 / 1.6 <= price / estimate <= 1.6
            if estimate is not None:
                assert type(estimate) is int and estimate > 0
            for candidate in answer["comparison"]["candidates"]:
                value = candidate.pop("finite_launch_ns")
                if candidate.get("reason") in ("not_admitted", "demoted", "insufficient_workspace"):
                    assert value is None
                if candidate["route"] == answer["executed"]:
                    assert value == estimate
            assert answer == baseline[i]
        assert alone[-1]["finite_launch_ns"] is None
        assert alone[0]["finite_launch_ns"] and alone[1]["finite_launch_ns"]
        assert alone[1]["forecast_method"] == "transfer"
        if mode == "graph":
            assert alone[0]["finite_launch_ns"] != round(alone[0]["ns"])
        else:
            assert alone[0]["ns"] is None
    wide, sliced, prefill = run([dict(rows[0], finite_launch=True, **extra) for extra in
                                 (dict(tokens=64), dict(parent_rows=8192), dict(prefill=True))])
    assert all("transfer" not in row for row in (wide, sliced, prefill))
    invalid = run([dict(rows[0], finite_launch=x) for x in (None, 1, "true")], error=True)
    assert all("error" in row for row in invalid)


def main():
    lab_timing()
    finite_launch()
    q = dict(PRICED, pci_id=0x2782, tokens=24, lanes=4)
    compare_routes(q)
    full, zero, absent, other, swiglu, again = run([
        q, dict(q, workspace_bytes=0), dict(q, workspace_bytes=None),
        dict(q, format="u4_g128_zp_fp16"), dict(q, epilogue="swiglu", parent_rows=12288), q])
    assert full == again and full["route_policy"] == "evidence"
    assert full["executed"] != full["rank_first"] and full["source"] == "selector"
    assert full["workspace_required"] > 0 and full["product"]["warp_instructions"] > 0
    assert zero["asked"] == full["executed"] != zero["executed"]
    assert zero["demotion"] == "workspace" and zero["workspace_required"] == 0
    assert absent["workspace_required"] == 0
    assert other["executed"] and other["rank_first"] is None  # format outside the ranker's list
    assert swiglu["cold_weight_ns"] == 2 * full["cold_weight_ns"]
    stream, = run([q], "stream")
    assert stream["ns"] is None and stream["source"] == "unavailable"
    # A hypothetical 96-row by 20-token tile with a nondividing K step. It has no name,
    # snapshot or selector entry and cannot change the route or inherit its point price.
    tile = dict(rows=96, tokens=20, step_k=192, pipe="s8", warp_instructions_per_step=400)
    trial, = run([dict(q, prototype=tile)])
    p = trial.pop("prototype")
    assert trial == full and p["ctas"] == 43 * 2
    steps = math.ceil(q["k"] / 192)
    assert p["s8_ops"] == 2 * p["ctas"] * 96 * 20 * steps * 192
    assert p["warp_instructions"] == p["ctas"] * steps * 400 and p["issue_ns"] > 0

    future = dict(cc=990, sms=110, driver=dict(memory_clock_khz=10000000,
                  memory_bus_bits=256, sm_clock_khz=2000000))
    serial = [dict(dram_bytes=504000), dict(ctas=1, warp_instructions=4000, s8_ops=128)]
    cold, partial, serial_price, incomplete = run([
        dict(future, format="q4k", n=4096, k=4096, tokens=4),
        dict(cc=89, sms=60, format="q4k", n=4096, k=4096, tokens=4),
        dict(pci_id=0x2782, work=serial), dict(future, work=serial)])
    assert cold["reason"] == "unlisted_architecture" and cold["cold_weight_ns"] > 0
    assert cold["executed"] is None and cold["ns"] is None
    assert partial["ns"] is None and partial["reason"] == "missing_roofline"
    first, second = serial_price["work"]
    assert math.isclose(first["ideal_ns"], 1000) and second["limiting"] == "issue"
    assert serial_price["ideal_ns"] == first["ideal_ns"] + second["ideal_ns"]
    assert incomplete["ideal_ns"] is None and incomplete["work"][0]["dram_ns"] > 0
    assert incomplete["ns"] is None and serial_price["ns"] is None
    assert incomplete["work"][1]["missing_rates"] == {
        "issue": "unlisted_architecture", "s8": "unlisted_architecture"}
    resource_checks(q, tile, full, future)

    invalid = ["{", [], dict(q, tokens=0), dict(q, tokens=1.5), dict(q, lanes=9),
               dict(q, n=2**24, k=2**24, tokens=8, sms=1),
               dict(q, cc=120), dict(q, n=2**64), dict(q, k=-1), dict(q, parent_rows=1),
               dict(q, workspace_bytes=-1), dict(q, epilogue="typo"), dict(q, policy="typo"),
               dict(q, preflll=True), dict(q, work=serial), dict(future, work=[{}]),
               dict(future, work=[dict(ctas=2, dram_bytes=-1)]), dict(q, prototype=dict(tile, rows=0)),
               dict(q, prototype=dict(tile, warp_instructions_per_step=2**64 - 1))]
    answers = run(invalid + [q], error=True)
    assert all(a.get("error") for a in answers[:-1]) and answers[-1] == full
    registry()


if __name__ == "__main__":
    main()
