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
STAGES = ("screen", "screen2", "one", "proof", "final")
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


STUDY = {
    "screen": (123653, 20, 8),
    "screen2": (123653, 20, 8),
    "one": (472103, 24, 4),
    "proof": (758761, 36, 8),
    "final": (1042733, 36, 8),
}
CONTROLS = ["route", "direct", "alt"]


def labels(stage, t):
    names = set(CONTROLS)
    if stage.startswith("screen"):
        for w in (4, 8, 16):
            for signal in ("pre", "wait", "stage", "alt"):
                names.add(f"s{w}_{signal}")
                if w >= 4*t:
                    names.add(f"f{w}_{signal}")
    elif stage == "one":
        for signal in ("pre", "alt"):
            names.update({"two16_" + signal, "two0_" + signal})
            if t <= 2:
                names.update({"one16_" + signal, "one0_" + signal})
            if t == 1:
                names.update({"two4_" + signal, "one8_" + signal})
    else:
        names.add("wave")
    return names


def folded(name, t):
    return name.startswith(("f", "one", "two")) or (t == 1 and name == "wave")


def logged(stage, path):
    lines = (path.parent / "test.log").read_text().splitlines()
    seed, turns, widths = STUDY[stage]
    header = re.fullmatch(r"NVIDIA GeForce (RTX \d+(?: Ti)?) sms=(\d+) "
                          rf"seed={seed} turns={turns} depth=83", lines[0])
    assert header and lines[-1] == f"PASS all {widths} widths"
    assert header[1].replace(" ", "_") == path.parent.name
    assert len(set(lines)) == len(lines)
    rest = set(lines[1:-1])
    occ = {}
    for t in range(1, widths + 1):
        wanted = labels(stage, t)
        for label in sorted(wanted):
            rx = re.compile(rf"occupancy T={t} name={label} W=(\d+) grid=(\d+) "
                            r"resident=(\d+) regs=(\d+) smem=(\d+) local=(\d+)")
            match, = (m for s in rest if (m := rx.fullmatch(s)))
            rest.remove(match[0])
            occ[t, label] = w, grid, resident, regs, smem, local = tuple(map(int, match.groups()))
            assert w in (4, 8, 16) and grid*w == 512 and min(resident, regs, smem) > 0
            if label == "wave" and stage == "final":
                assert w == 16 and local == 0
                assert smem == (13488 if t == 1 else 22704)
            for mode in ("up", "chain"):
                edges = 83*(1 + int(mode == "chain") + int(not folded(label, t))) - 1
                rest.remove(f"PDL T={t} mode={mode} arm={label} edges={edges}")
        rx = re.compile(rf"T={t} oracle_abs=([\d.e+-]+) PASS {len(wanted)} arms NT=1 "
                        rf"bands=(?:4|2) W=(4|8|16)")
        match, = (m for s in rest if (m := rx.fullmatch(s)))
        assert 0 <= float(match[1]) <= 0.015625
        rest.remove(match[0])
    assert not rest
    return header[1], int(header[2]), occ


def evidence(stage, path):
    board, sms, occ = logged(stage, path)
    seed, turns, widths = STUDY[stage]
    times = collections.defaultdict(dict)
    order = collections.defaultdict(list)
    with path.open(newline="") as f:
        rows = csv.DictReader(f)
        assert rows.fieldnames == "seed,T,nt,fold,cache,turn,trial,us".split(",")
        for r in rows:
            t, i, mode = int(r["T"]), int(r["turn"]), r["cache"]
            name, us = r["trial"], float(r["us"])
            assert 0 <= i < turns and 1 <= t <= widths and mode in ("up", "chain")
            assert int(r["seed"]) == seed and r["nt"] == "1" and None not in r
            assert int(r["fold"]) == int(folded(name, t)) and 0 < us < 1000
            assert i not in times[t, mode, name]
            times[t, mode, name][i] = us
            order[t, mode, i].append(name)
    for t in range(1, widths + 1):
        names = labels(stage, t)
        for mode in ("up", "chain"):
            starts = range(0, turns, 2)
            for i in starts:
                assert set(order[t, mode, i]) == names
                assert order[t, mode, i] == order[t, mode, i+1][::-1]
            pairs = {}
            for name in sorted(names):
                v = times[t, mode, name]
                pairs[name] = [(v[i]+v[i+1])/2 for i in starts]
            best = min(CONTROLS, key=lambda a: MEDIAN(pairs[a]))
            for name, data in pairs.items():
                ratio = [x/y for x, y in zip(pairs[best], data)]
                wrp, grid, resident, regs, smem, local = occ[t, name]
                yield dict(run=stage, device=board, sms=sms, seed=seed, T=t, mode=mode,
                           arm=name, fold=int(folded(name, t)), warps=wrp, grid=grid,
                           resident=resident, regs=regs, smem=smem, local=local,
                           best=best, before_us=MEDIAN(pairs["route"]), best_us=MEDIAN(pairs[best]),
                           measured_us=MEDIAN(data),
                           vs_dispatch=MEDIAN(x/y for x,y in zip(pairs["route"], data)),
                           vs_best=MEDIAN(ratio), min_vs_best=min(ratio),
                           over5=sum(x >= 1.05 for x in ratio), pairs=len(data))


def sass(stem, expected):
    table = {}
    for row in (BASE / "sass" / (stem + ".sass.txt")).read_text().splitlines():
        key, count, sha, loads = row.split(" ", 3)
        assert key not in table and int(count) > 0
        assert re.fullmatch("[0-9a-f]{64}", sha)
        table[key] = count, sha, loads
    assert len(table) == expected
    return table


def main():
    models = {kit(stage) for stage in STAGES if stage != "screen2"}
    assert len(models) == 1
    assert hashlib.sha256(models.pop()).hexdigest() == (
        "0173eceb64e84bc2b0e6812f4c1302498e10554dcd4d90c51133542ee24700de")
    before = sass("base2415", 131)
    assert before == sass("base120", 131)
    after = sass("final2415", 132)
    subset = sass("final", 10)
    assert after.items() >= before.items() and after.items() >= subset.items()
    new, = set(after) - set(before)
    assert new in subset and new.startswith("up_kernel") and after[new][2] == "136,40,56,88"
    result = []
    for stage in STAGES:
        paths = sorted((BASE / "samples" / stage).glob("RTX_*/run.csv"))
        assert paths
        for path in paths:
            result.extend(evidence(stage, path))
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=result[0].keys(), lineterminator="\n")
    writer.writeheader()
    for row in result:
        writer.writerow({k: f"{v:.6f}" if isinstance(v, float) else v for k,v in row.items()})
    data = buf.getvalue().encode()
    if sys.argv[1:] == ["--check"]:
        assert (BASE / "cells.csv").read_bytes() == data
        print(f"PASS {len(result)} arm summaries, source manifests, SASS tables and samples")
    elif not sys.argv[1:]:
        sys.stdout.buffer.write(data)
    else:
        raise SystemExit("use --check or redirect stdout to cells.csv")


if __name__ == "__main__":
    main()
