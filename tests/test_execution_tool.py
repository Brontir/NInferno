"""Black-box checks for route-analyzer --execution. No GPU or installed packages."""
import json
import math
import subprocess
import sys
from pathlib import Path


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
    shape = dict(format="q4k", n=4096, k=4096, tokens=24, lanes=4)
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


def main():
    q = dict(pci_id=0x2782, format="q4k", n=4096, k=4096, tokens=24, lanes=4)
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
    assert p["s8_ops"] == 2 * p["ctas"] * 96 * 20 * 22 * 192
    assert p["warp_instructions"] == p["ctas"] * 22 * 400 and p["issue_ns"] > 0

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
