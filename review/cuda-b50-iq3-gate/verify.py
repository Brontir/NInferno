#!/usr/bin/env python3
"""Offline verification of paired IQ3 GateUp event files and correctness receipts."""
import csv
import hashlib
import math
from pathlib import Path
import re
import statistics as st
import sys
from collections import defaultdict

ROOT = Path(__file__).resolve().parent
CSV = csv.writer(sys.stdout, lineterminator="\n")


def note(*args):
    print(*args, file=sys.stderr)

PRIMARY = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)
FORMATS = ("XXS-frag", "XXS-natural", "S")
KITS = {
    "screen": "d5d9d8f5359811758d0c1b6a66dba65fc2bd9788db2a27c23bf3d68a44a953cc",
    "confirm": "27ad606641174a077aaa115942308829ca08dba765232e3d18fe32651bba252a",
    "wide": "6a14b507a1076d1841522634700eacc832c724b61e3fdc42119cbe86ada65260",
}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def expected(phase):
    for fmt in range(3):
        if phase == "screen":
            for k, f in ((2816, 704), (2304, 1152), (2048, 512), (3072, 512), (1280, 384)):
                for t in PRIMARY if k in (2304, 2816) else (1, 8, 32):
                    yield ("plain", "screen", fmt, k, f, "spread", t)
            continue
        model, k, f = ("gemma", 2816, 704) if fmt == 2 else ("ink", 2304, 1152)
        for layout in ("plain", "relocated") if phase == "confirm" else ("plain",):
            for regime in ("spread", "scatter", "repeat"):
                for t in PRIMARY:
                    yield (layout, model, fmt, k, f, regime, t)
        if phase != "confirm":
            continue
        for width in range(1024, 4353, 256):
            if width == k:
                continue
            rows = {2816: 704, 2304: 1152}.get(width, 256)
            for t in PRIMARY if rows != 256 else (1, 4, 8, 16, 32):
                yield ("plain", "synthetic", fmt, width, rows, "spread", t)


def read_samples(phase, file):
    wide = phase == "wide"
    grouped = defaultdict(list)
    seeds = set()
    with file.open(encoding="utf-8-sig", newline="") as stream:
        for x in csv.DictReader(stream):
            seeds.add(int(x["seed"]))
            fmt, k, f, t, hot, skew = (int(x[field]) for field in ("fmt", "h", "f", "t", "hot", "skew"))
            regime = {(0, 0): "scatter", (0, 1): "spread", (1, 0): "repeat"}[hot, skew]
            layout = "plain" if wide else x["layout"]
            source = ("gemma" if fmt == 2 else "ink") if wide else x["real"]
            key = layout, source, fmt, k, f, regime, t
            require(int(x["sample"]) == len(grouped[key]), f"sample missing or repeated at {key}")
            if not wide:
                require((x["arm"], x["base"], x["warm"]) == ("F", "A", "0"), "unexpected arm")
            def avg(prefix):
                pair = [float(x[f"{prefix}{i}_us"]) for i in (1, 2)]
                require(all(math.isfinite(z) and z > 0 for z in pair), "invalid time")
                return sum(pair) / 2
            a = avg("a")
            w = avg("w") if wide else a
            b = avg("f" if wide else "b")
            grouped[key].append((a, w, b, min(a, w) / b))
    require(len(seeds) == 1, "expected one seed")
    missing = set(expected(phase)) ^ grouped.keys()
    require(not missing, f"unexpected or missing cells {list(missing)[:4]}")
    sizes = {len(v) for v in grouped.values()}
    require(len(sizes) == 1 and next(iter(sizes)) % 2, "inconsistent/even sample counts")
    cells = {key: tuple(map(st.median, zip(*values))) for key, values in grouped.items()}
    return cells, sizes.pop(), seeds.pop()


def verify_log(phase, file, count):
    log = file.read_text(encoding="utf-8", errors="replace")
    chunks = re.findall(r"cases=(\d+) checks=(\d+) mismatches=(\d+)", log)
    checks = sum(int(q[1]) for q in chunks)
    require(all(int(q[2]) == 0 for q in chunks) and "FAIL " not in log, "correctness failure")
    require(checks == {"confirm": 1692, "screen": 174, "wide": 360}[phase], "missing byte checks")
    routes = log.count("PASS route: 16 K values, 11 negatives")
    require(routes == (9 if phase == "confirm" else 0), "capture checks missing")
    devices = set(re.findall(r"device=(.*?) sm=(\d+) arms=F samples=(\d+)", log))
    require(len(devices) == 1, "GPU missing or changed")
    device, sm, ns = devices.pop()
    require(int(ns) == count, "sample count differs between log and CSV")
    require(set(re.findall(r"pdl_capability=(\d+)", log)) == {str(int(int(sm) >= 90))}, "PDL mismatch")
    return device, checks


def print_stats(label, values, wide):
    a, w, b, q = zip(*values)
    gm = st.geometric_mean
    controls = f" W={gm(w):.3f}" if wide else ""
    note(f"  {label:27} n={len(q):3d} A={gm(a):.3f}{controls} F={gm(b):.3f} "
          f"speedup={gm(q):.5f}x min={min(q):.5f}x >=1.05={sum(z >= 1.05 for z in q)} "
          f"slower={sum(z < 1 for z in q)}")
    return gm(q)


def verify(phase, folder):
    cells, ns, seed = read_samples(phase, folder / "run.csv")
    device, checks = verify_log(phase, folder / "test.log", ns)
    note(f"{phase} {device} seed={seed} {len(cells)} cells, {ns} samples, {checks} byte checks")
    groups = defaultdict(list)
    for (layout, source, fmt, k, f, regime, t), point in sorted(cells.items()):
        complete = k % 2048 == 0
        a, w, candidate, speedup = point
        CSV.writerow([phase, device, layout, source, FORMATS[fmt], k, f, regime, t,
                      "same" if complete else "partial", ns, seed, f"{a:.8f}",
                      f"{w:.8f}" if phase == "wide" else "", f"{candidate:.8f}", f"{speedup:.8f}"])
        groups["4 same kernel" if complete else "3 partial"].append(point)
        if source in ("ink", "gemma"):
            groups["2 real " + regime].append(point)
        if layout == "plain" and regime == "spread" and k in (2304, 2816):
            groups[f"1 {source} {FORMATS[fmt]} {k}"].append(point)
        if not complete and point[3] < 1:
            note("  loss", layout, source, FORMATS[fmt], k, f, regime, t, f"{point[3]:.5f}x")
    result = {}
    for label, rows in sorted(groups.items()):
        ratio = print_stats(label, rows, phase == "wide")
        if label.startswith("1 "):
            result[label] = ratio
    return device, result


def main():
    CSV.writerow(["phase", "gpu", "layout", "data", "format", "k", "f", "regime", "t",
                  "comparison", "samples", "seed", "stock8_us", "stock32_us", "candidate_us", "speedup"])
    if len(sys.argv) > 1:
        phase, folder = sys.argv[1:]
        verify(phase, Path(folder))
        return
    passes = defaultdict(set)
    for phase, digest in KITS.items():
        kit = ROOT / "kits" / (phase + ".tgz")
        require(hashlib.sha256(kit.read_bytes()).hexdigest() == digest, f"check kit hash {phase}")
        folders = sorted((ROOT / "samples" / phase).glob("RTX_*"))
        require(folders, f"no samples for {phase}")
        for folder in folders:
            device, result = verify(phase, folder)
            if phase == "confirm":
                for label, speedup in result.items():
                    if speedup >= 1.05:
                        passes[label].add(device)
    note("Primary confirmation devices meeting 1.05x:", {k: len(v) for k, v in passes.items()})
    require(len(passes) == 6 and all(len(v) >= 2 for v in passes.values()), "frozen gate not met")


if __name__ == "__main__":
    main()
