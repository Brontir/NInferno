"""Verify every expected cell, ordered pair and exactness marker and replay medians."""

import csv, math, json, sys, tarfile, hashlib
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

root = Path(__file__).parent
records = json.loads((root / "runs.json").read_text())


def check(ok, *why):
    if not ok:
        raise ValueError(why)


def arms(stage, width):
    if stage == "sync":
        a = "flat x2 x4 x4use x8use pair quad wide".split()
        if width & (width - 1) == 0:
            a += ["mask2", "mask4", "mask8"]
        return a
    return "flat x2 x4 mask4 slices x4short".split()


def shapes(stage):
    cells, logs = {}, []

    def add(w, t, s, stress=False):
        a = arms(stage, w)
        planes = (
            1
            if stress
            else s
            if stage in ("rotate", "extra", "mixed", "held", "chat")
            else 8
        )
        if stage == "chat" and not stress:
            planes = 14 if s == 35 else 23
        logs.append(
            f"w={w} t={t} slices={s} planes={planes} arms={len(a) + int(stress)} equal"
        )
        if not stress:
            cells[w, t, s] = (
                a,
                planes
                if stage in ("rotate", "extra", "mixed", "held", "chat")
                else 32
                if t <= 1024
                else 16,
            )

    if stage == "sync":
        for s in (35, 42):
            add(256, 257, s, True)
            for t in (65, 128, 256, 512, 1024, 2048, 4096):
                add(256, t, s)
        for w in (64, 128, 192, 320, 384, 448):
            for t in (65, 512, 4096):
                add(w, t, 35)
    elif stage == "hold":
        for w in (64, 128, 256):
            add(w, 65536 // w + 1, 42, True)
            for s in (35, 42):
                for t in (65, 127, 256, 512, 1024, 2048, 4096):
                    add(w, t, s)
            for t in (65, 512, 4096):
                add(w, t, 1)
    else:
        for s in (35, 42):
            add(256, 257, s, True)
            for t in (65, 257, 1024, 2048, 4096, 4097):
                add(256, t, s)
    return cells, logs


for kit in ["test", "sync", "hold", "rotate", "mixed", "chat"]:
    with tarfile.open(root / "kits" / (kit + ".tgz")) as f:
        for ln in f.extractfile("files.sha256").read().decode().splitlines():
            sig, name = ln.split(maxsplit=1)
            check(
                sig == hashlib.sha256(f.extractfile(name).read()).hexdigest(), kit, name
            )
out = csv.writer(sys.stdout, lineterminator="\n")
out.writerow(
    "stage gpu nvcc seed cycles width tokens slices calls arm before_us forced_us after_us gain_pct forced_pct with_short_pct trial_pct positive".split()
)
for stage, gpu, n, seed, nvcc in records:
    folder = root / "samples" / stage / gpu
    log = (folder / "test.log").read_text(encoding="utf-8")
    check(("BUILD cuda134" in log) == (nvcc == "13.4.59"), folder)
    if stage == "test":
        # The entire unsynchronized pilot is excluded, even successful runs.
        check("FAIL x2 differs" in log or log.endswith("all fields equal\n"), folder)
        continue
    cells, logs = shapes(stage)
    check(log.endswith("all fields equal\n") and "FAIL" not in log, folder)
    check([ln for ln in log.splitlines() if ln.startswith("w=")] == logs, folder)
    times = defaultdict(dict)
    for row in csv.DictReader((folder / "run.csv").open()):
        key = tuple(int(row[k]) for k in ("w", "t", "slices"))
        a, depth = cells[key]
        i = int(row["turn"])
        arm = row["arm"]
        u = float(row["us"])
        check(
            int(row["calls"]) == depth
            and 0 <= i < 2 * n
            and arm in a
            and arm not in times[key, i]
            and math.isfinite(u)
            and u > 0,
            folder,
            key,
            row,
        )
        times[key, i][arm] = u
    for key, (a, depth) in cells.items():
        pairs = []
        for i in range(0, n * 2, 2):
            x, y = times[key, i], times[key, i + 1]
            check(set(x) == set(a) and list(x) == list(reversed(y)), folder, key, i)
            pairs.append({arm: (x[arm] + y[arm]) / 2 for arm in a})
        for arm in a[1:]:
            stock = ["flat", "x2", "x4"]
            options = stock + (["x4short"] if stage != "sync" else ["x4use"])
            us = lambda k: median(z[k] for z in pairs)
            best = lambda z: min(z[k] for k in stock)

            def ratio(keys):
                return 100 * (
                    median(min(z[k] for k in keys) / z[arm] for z in pairs) - 1
                )

            nums = [
                us("flat"),
                median(map(best, pairs)),
                us(arm),
                ratio(["flat"]),
                ratio(stock),
                ratio(options),
                ratio([k for k in a if k != arm]),
            ]
            out.writerow(
                [
                    stage,
                    gpu,
                    nvcc,
                    seed,
                    n,
                    *key,
                    depth,
                    arm,
                    *[f"{x:.6f}" for x in nums],
                    sum(z["flat"] > z[arm] for z in pairs),
                ]
            )
