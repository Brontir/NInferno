#!/usr/bin/env python3
"""Verify the paired Q8 Combine samples and print a deterministic LF CSV."""
import collections
import csv
import hashlib
import io
import math
import re
import statistics
import sys
import tarfile
from pathlib import Path, PurePosixPath

BASE = Path(__file__).resolve().parent
STAGES = ("screen", "wave4")
MEDIAN = statistics.median

if not __debug__:
    raise SystemExit("Run Python without -O")


def kit(stage):
    """Check all member names and hashes without extracting or running kit code."""
    with tarfile.open(BASE / "kits" / (stage + ".tgz")) as archive:
        files = {}
        for item in archive:
            path = PurePosixPath(item.name)
            assert item.isfile() and item.name not in files and not path.is_absolute()
            assert ".." not in path.parts and "\\" not in item.name and ":" not in item.name
            assert item.size < 2**20
            files[item.name] = archive.extractfile(item).read()
    manifest = files.pop("files.sha256").decode("utf-8").splitlines()
    assert sorted(manifest) == sorted(hashlib.sha256(data).hexdigest() + "  " + name
                                      for name, data in files.items())
    return files["model.sha256"]


def labels(stage, h, t):
    if h != 2048:
        return {"route", "wave"}
    labels = {"stock", "route", "wave"}
    if t <= 4:
        labels.add("separate")
    if stage == "screen":
        labels.add("w16")
        if t <= 4:
            labels.update(("sep4", "sep8"))
        if t <= 2 or t > 4:
            labels.add("w8")
        if t == 1 or t > 4:
            labels.add("w4")
    return labels


def tile(stage, h, t, sms):
    if t <= 4 and h != 2048:
        return "dynamic", 16
    if h <= 32 * sms:
        return "existing", (4 if t == 1 or t > 4 else 8 if t == 2 else 16)
    if stage == "screen":
        if h <= 64 * sms:
            return "probe", (4 if t == 1 or t > 4 else 8 if t == 2 else 16)
    elif h <= 80 * sms:
        if h > 64 * sms and t <= 4:
            return "split", 4
        if t == 1 or t > 4:
            return "short", 4
    return "generic", 16


def evidence(stage, path):
    board = path.parent.name
    lines = path.with_name("test.log").read_text(encoding="utf-8").splitlines()
    match = re.fullmatch(r"NVIDIA (.+) sms=(\d+) seed=(\d+) turns=(\d+) depth=83", lines[0])
    assert match, path
    gpu, sms, seed, turns = match.groups()
    sms, seed, turns = int(sms), int(seed), int(turns)
    assert turns >= 4 and turns % 2 == 0 and seed > 0
    assert lines[-1] == ("PASS matrix" if stage != "screen" else "PASS all 8 widths")
    shapes = {2048}
    if stage != "screen":
        shapes = set(range(512, max(4096, min(10240, sms * 80)) + 1, 512))
    rounds = {h: turns if h == 2048 else min(12, turns) for h in shapes}
    occupancy = {}
    checks = {}
    h = 2048 if stage == "screen" else None
    headers, passed = set(), set()
    for line in lines[1:]:
        if line.startswith("H="):
            h, synthetic, count = map(int, re.fullmatch(
                r"H=(\d+) synthetic=(\d+) rounds=(\d+)", line).groups())
            assert h in shapes and h not in headers and synthetic == int(h != 2048)
            assert count == rounds[h]
            headers.add(h)
        elif line.startswith("occupancy "):
            t, name, warps, grid, resident, regs, shared = re.fullmatch(
                r"occupancy T=(\d+) name=(\w+) W=(\d+) grid=(\d+) resident=(\d+) "
                r"regs=(\d+) smem=(\d+)", line).groups()
            key = h, int(t), name
            assert key not in occupancy and int(grid) * 4 * int(warps) == h
            assert int(resident) > 0 and int(regs) > 0
            occupancy[key] = tuple(map(int, (warps, grid, resident, regs, shared)))
        elif line.startswith("T="):
            t, error, n, bands, warps, fold = re.fullmatch(
                r"T=(\d+) oracle_abs=(\S+) PASS (\d+) arms NT=1 bands=(\d+) W=(\d+) in_cta=(\d+)",
                line).groups()
            t = int(t)
            assert (h, t) not in checks and int(n) == len(labels(stage, h, t))
            assert int(fold) == int(t <= 4) and int(bands) in (1, 2, 4)
            assert int(warps) == tile(stage, h, t, sms)[1] == occupancy[h, t, "wave"][0]
            assert math.isfinite(float(error)) and float(error) >= 0
            checks[h, t] = error
        elif line.startswith("PASS all 8 widths H="):
            x = int(line.split("=")[-1])
            assert x == h and h not in passed
            passed.add(h)
        else:
            assert line == lines[-1]
    if stage != "screen":
        assert headers == passed == shapes
    assert set(checks) == {(h, t) for h in shapes for t in range(1, 9)}
    assert set(occupancy) == {(h, t, a) for h, t in checks for a in labels(stage, h, t)}

    times = collections.defaultdict(lambda: collections.defaultdict(dict))
    order = collections.defaultdict(list)
    with path.open(newline="", encoding="utf-8") as file:
        for record in csv.DictReader(file):
            h = int(record.get("H", 2048))
            t = int(record["T"])
            key = h, t, record["cache"]
            assert int(record["seed"]) == seed and int(record["nt"]) == 1
            assert int(record["fold"]) == int(t <= 4)
            arm, turn = record["trial"], int(record["turn"])
            us = float(record["us"])
            assert 0 < us < 1000 and turn not in times[key][arm]
            times[key][arm][turn] = us
            order[key, turn].append(arm)
    assert set(times) == {(h, t, mode) for h, t in checks for mode in ("chain", "up")}
    for key in sorted(times):
        h, t, mode = key
        data = times[key]
        count = rounds[h]
        assert set(data) == labels(stage, h, t)
        assert all(sorted(v) == list(range(count)) for v in data.values())
        assert all(order[key, i] == order[key, i + 1][::-1] for i in range(0, count, 2))
        pairs = {a: [(v[i] + v[i + 1]) / 2 for i in range(0, count, 2)] for a, v in data.items()}
        controls = [a for a in ("stock", "separate", "route") if a in pairs]
        best = min(controls, key=lambda a: MEDIAN(pairs[a]))
        action = tile(stage, h, t, sms)[0]
        for arm in sorted(pairs):
            ratios = [x / y for x, y in zip(pairs[best], pairs[arm])]
            rel = [x / y for x, y in zip(pairs["route"], pairs[arm])]
            w, grid, resident, regs, shared = occupancy[h, t, arm]
            yield dict(run=stage, board=board, gpu=gpu, sms=sms, seed=seed, H=h, T=t, mode=mode,
                       action=action, arm=arm, pairs=len(ratios), best=best,
                       before_us=f"{MEDIAN(pairs['route']):.6f}", best_us=f"{MEDIAN(pairs[best]):.6f}",
                       after_us=f"{MEDIAN(pairs[arm]):.6f}", vs_2409=f"{MEDIAN(rel):.6f}",
                       vs_best=f"{MEDIAN(ratios):.6f}", min_vs_best=f"{min(ratios):.6f}",
                       over5=sum(v >= 1.05 for v in ratios), oracle_abs=checks[h, t],
                       warps=w, grid=grid, resident=resident, registers=regs, shared_bytes=shared)


def main():
    assert kit("screen") == kit("wave4")
    output = io.StringIO(newline="")
    writer = None
    stages = STAGES + (("repeat",) if (BASE / "samples" / "repeat").exists() else ())
    for stage in stages:
        samples = sorted((BASE / "samples" / stage).glob("RTX_*/run.csv"))
        assert samples, stage
        for path in samples:
            for row in evidence(stage, path):
                if writer is None:
                    writer = csv.DictWriter(output, fieldnames=list(row), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
    result = output.getvalue().encode("utf-8")
    if sys.argv[1:] == ["--check"]:
        assert result == (BASE / "cells.csv").read_bytes()
        print("PASS", len(result.splitlines()) - 1, "summary rows")
    else:
        sys.stdout.buffer.write(result)


if __name__ == "__main__":
    main()
