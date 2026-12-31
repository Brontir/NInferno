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
STAGES = ("screen", "warp", "sub", "release")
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
    "screen": (151171, 20, 83, tuple(range(1,9))),
    "warp": (536411, 20, 83, tuple(range(1,9))),
    "sub": (1616519, 36, 84, (*range(1,9), 12, 16)),
    "release": (1856471, 36, 84, (*range(1,9), 12, 16)),
}
CONTROLS = ["route", "w4", "w8", "w16"]


def labels(stage, t, nt):
    names = set(CONTROLS)
    if stage in ("sub", "release"):
        names.add("pair")
        if nt == 2:
            names.remove("w4")
    else:
        for w in (4,8):
            names.update(f"{arm}{w}" for arm in ("fixed","banks","direct"))
            if stage == "warp" and t <= w:
                names.update(f"{arm}{w}" for arm in ("d","p","s"))
    return names


def logged(stage, path):
    lines = (path.parent / "test.log").read_text().splitlines()
    seed, turns, depth, widths = STUDY[stage]
    header = re.fullmatch(r"NVIDIA GeForce (RTX \d+(?: Ti| SUPER)?) sms=(\d+) "
                          rf"seed={seed} turns={turns} depth={depth}", lines[0])
    assert header and lines[-1] == f"PASS all {len(widths)} widths"
    assert header[1].replace(" SUPER", "S").replace(" ", "_") == path.parent.name
    assert len(set(lines)) == len(lines)
    rest = set(lines[1:-1])
    occ = {}
    sms = int(header[2])
    early = header[1].startswith("RTX 50")
    for t in widths:
        rx = re.compile(rf"T={t} PASS (\d+) arms NT=([12]) bands=([124]) W=(4|8|16)")
        match, = (m for s in rest if (m := rx.fullmatch(s)))
        rest.remove(match[0])
        total, nt, bands, last = map(int, match.groups())
        wanted = labels(stage, t, nt)
        assert total == len(wanted)
        if stage in ("sub", "release"):
            rest.remove(f"scratch T={t} shared PASS")
        tiles = (t + nt*8 - 1) // (nt*8)
        fold = early and stage not in ("sub", "release") and t == 1 or not early and t <= 4 and 128 <= 4*sms
        if not early and t <= 4 and 128 > 5*sms:
            fold = True
        expected = 8 if not early and t <= 8 and bands >= 2 else 16//bands
        for label in sorted(wanted):
            rx = re.compile(rf"occupancy T={t} name={label} W=(\d+) grid=(\d+) "
                            r"resident=(\d+) regs=(\d+) smem=(\d+) local=(\d+)")
            match, = (m for s in rest if (m := rx.fullmatch(s)))
            rest.remove(match[0])
            w, grid, resident, regs, smem, local = map(int, match.groups())
            assert w in (4, 8, 16) and grid*w == 256*tiles and min(resident, regs, smem) > 0
            if label == "route":
                assert w*bands == 16
            elif label == "pair":
                assert w == expected == last
            else:
                assert label.endswith(str(w))
            occ[t,label] = (nt, bands, int(fold), w, grid, resident, regs, smem, local)
            for mode in ("down", "chain"):
                nodes = depth*(1+int(mode == "chain")*(2-int(fold)))
                edges = nodes-1 if early else 0
                rest.remove(f"PDL T={t} mode={mode} arm={label} edges={edges}")
    assert not rest
    return header[1], sms, occ


def evidence(stage, path):
    board, sms, occ = logged(stage, path)
    seed, turns, depth, widths = STUDY[stage]
    times = collections.defaultdict(dict)
    order = collections.defaultdict(list)
    with path.open(newline="") as f:
        rows = csv.DictReader(f)
        assert rows.fieldnames == "seed,T,nt,fold,cache,turn,trial,us".split(",")
        for r in rows:
            t, i, mode = int(r["T"]), int(r["turn"]), r["cache"]
            name, us = r["trial"], float(r["us"])
            assert 0 <= i < turns and t in widths and mode in ("down", "chain")
            nt, bands, fold = occ[t,name][:3]
            assert int(r["seed"]) == seed and int(r["nt"]) == nt and None not in r
            assert int(r["fold"]) == fold and 0 < us < 1000
            assert i not in times[t, mode, name]
            times[t, mode, name][i] = us
            order[t, mode, i].append(name)
    for t in widths:
        names = labels(stage, t, occ[t,"route"][0])
        for mode in ("down", "chain"):
            starts = range(0, turns, 2)
            for i in starts:
                assert set(order[t, mode, i]) == names
                assert order[t, mode, i] == order[t, mode, i+1][::-1]
            pairs = {}
            for name in sorted(names):
                v = times[t, mode, name]
                pairs[name] = [(v[i]+v[i+1])/2 for i in starts]
            best = min((k for k in CONTROLS if k in pairs), key=lambda a: MEDIAN(pairs[a]))
            for name, data in pairs.items():
                ratio = [x/y for x, y in zip(pairs[best], data)]
                before = [x/y for x, y in zip(pairs["route"], data)]
                saved = [x-y for x, y in zip(pairs["route"], data)]
                nt, bands, fold, wrp, grid, resident, regs, smem, local = occ[t,name]
                yield dict(run=stage, device=board, sms=sms, seed=seed, depth=depth, T=t, mode=mode,
                           arm=name, original_bands=bands, nt=nt, up_fold=fold, warps=wrp,
                           grid=grid, resident=resident, regs=regs, smem=smem, local=local,
                           best=best, before_us=MEDIAN(pairs["route"]), best_us=MEDIAN(pairs[best]),
                           measured_us=MEDIAN(data), saved_us=MEDIAN(saved),
                           vs_dispatch=MEDIAN(before), vs_best=MEDIAN(ratio),
                           min_vs_dispatch=min(before), over5=sum(x >= 1.05 for x in before),
                           over_quarter_us=sum(x >= 0.25 for x in saved), pairs=len(data))



def sass(stem, expected):
    table = {}
    for row in (BASE / "sass" / (stem + ".table")).read_text().splitlines():
        key, count, sha, loads, calls = row.split()
        assert key not in table and int(count) > 0
        assert re.fullmatch("[0-9a-f]{64}", sha)
        table[key] = count, sha, loads, calls
    assert len(table) == expected
    return table


def main():
    models = {kit(stage) for stage in STAGES}
    assert len(models) == 1
    assert hashlib.sha256(models.pop()).hexdigest() == (
        "0173eceb64e84bc2b0e6812f4c1302498e10554dcd4d90c51133542ee24700de")
    assert sass("base2415",131) == sass("subfinal120",131)
    for arch in ("86","89"):
        before = sass("original"+arch,171)
        after = sass("subfinal"+arch,172)
        assert after.items() >= before.items()
        added, = set(after) - set(before)
        assert added.startswith("down_kernel") and after[added][2] == "0"
        for run in ("sub","release"):
            kit_hashes = sass(run+arch,22)
            for name, row in kit_hashes.items():
                target = name.replace("down_original","down_kernel")
                if run == "sub" and name.startswith("down_kernel") and name != added:
                    # An earlier compiler schedule for unselected generic kernels.
                    continue
                assert after[target] == row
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
