"""Audit complete case coverage, exact byte checks and paired per-kernel timings."""

from pathlib import Path
import math, csv, hashlib, tarfile, json, sys
from collections import defaultdict
from statistics import median

root = Path(__file__).parent
records = json.loads((root / "runs.json").read_text())


def check(ok, *why):
    if not ok:
        raise ValueError(why)


def expected(stage):
    cells = {}
    lines = []
    final = stage in ("narrow", "rotate", "bound", "aligned")
    arms = (
        ["stock", "packed", "compact", "pair"]
        if final
        else ["stock", "wide", "fold", "narrow"]
    )
    if stage == "packed":
        arms += ["packed", "compact"]
    if final:
        lines.append("4194304 pair lanes equal")
    for norm in (0, 1):
        edges = (
            [
                512,
                514,
                766,
                768,
                770,
                1022,
                1024,
                1026,
                1152,
                1278,
                1280,
                1282,
                1534,
                1536,
            ]
            if final
            else [512, 514, 768, 1022, 1024, 1026, 1152, 1216, 1534, 1536]
        )
        for d in edges:
            lines.append(
                f"d={d} t={65536 // d + 1} norm={norm} stress=1 arms={len(arms)} equal"
            )
        for d in (
            [
                512,
                576,
                640,
                704,
                768,
                832,
                896,
                898,
                960,
                1024,
                1088,
                1152,
                1216,
                1278,
                1280,
            ]
            if stage == "aligned"
            else [512, 640, 768, 898, 1024, 1152, 1278, 1280]
            if stage == "bound"
            else [512, 768, 896, 1024, 1152, 1280, 1408, 1536]
            if final
            else [768, 1024, 1152, 1280, 1536]
        ):
            grids = (
                [9, 144, 324, 576, 900, 1296, 1764, 2304, 3600, 4096]
                if stage == "rotate"
                else [9, 144, 576, 1296, 2304] + ([4096] if final else [])
            )
            if stage == "bound":
                grids = [
                    36,
                    81,
                    225,
                    441,
                    729,
                    900,
                    961,
                    1048576 // d,
                    1048576 // d + 1,
                    2304,
                ]
            if stage == "aligned":
                grids = [9, 144, 225, 324, 576, 900, 1048576 // d, 1048576 // d + 1]
            for t in grids:
                lines.append(f"d={d} t={t} norm={norm} stress=0 arms={len(arms)} equal")
                cells[d, t, norm] = (
                    arms,
                    8
                    if stage in ("rotate", "bound", "aligned")
                    else 16
                    if t <= 576
                    else 6,
                )
    return cells, lines


for kit in ("vision", "packed", "narrow", "rotate", "bound", "aligned"):
    with tarfile.open(root / "kits" / (kit + ".tgz")) as f:
        for line in f.extractfile("files.sha256").read().decode().splitlines():
            sig, name = line.split(maxsplit=1)
            check(
                sig == hashlib.sha256(f.extractfile(name).read()).hexdigest(), kit, name
            )
out = csv.writer(sys.stdout, lineterminator="\n")
out.writerow(
    "stage gpu sm nvcc seed cycles d t norm calls arm before_us after_us gain_pct alternate_pct better exact".split()
)
check(len({(v[0], v[1]) for v in records}) == len(records), "duplicate input")
for stage, gpu, n, seed, nvcc in records:
    folder = root / "samples" / stage / gpu
    log = (folder / "test.log").read_text(encoding="utf-8")
    check(log.endswith("all fields equal\n") and "FAIL" not in log, folder)
    check(("BUILD cuda134" in log) == (nvcc == "13.4.59"), folder)
    rows = list(csv.DictReader((folder / "run.csv").open()))
    cells, lines = expected(stage)
    check(
        [k for k in log.splitlines() if k.startswith(("d=", "4194304 pair"))] == lines,
        folder,
        "case coverage",
    )
    times = defaultdict(dict)
    for row in rows:
        key = tuple(int(row[k]) for k in "d t norm".split())
        i = int(row["turn"])
        u = float(row["us"])
        arm = row["arm"]
        check(
            arm in cells[key][0]
            and 0 <= i < 2 * n
            and arm not in times[key, i]
            and math.isfinite(u)
            and u > 0
            and int(row["calls"]) == cells[key][1],
            folder,
            row,
        )
        times[key, i][arm] = u
    for key, (arms, calls) in cells.items():
        pairs = []
        for i in range(0, n * 2, 2):
            x, y = times[key, i], times[key, i + 1]
            check(set(x) == set(arms) and list(x) == list(reversed(y)), folder, key, i)
            pairs.append({arm: (x[arm] + y[arm]) / 2 for arm in arms})
        options = ["stock"]
        for arm in [k for k in arms if k not in options]:
            trials = [k for k in arms if k not in options and k != arm] or options

            def time(names):
                return [min(x[k] for k in names) for x in pairs]

            base = time(["stock"])
            forced = time(options)
            after = time([arm])
            alternate = time(trials)

            def pct(u):
                return 100 * (median(x / y for x, y in zip(u, after)) - 1)

            out.writerow(
                [
                    stage,
                    gpu,
                    {"2": 75, "3": 86, "4": 89, "5": 120}[gpu.split("_")[1][0]],
                    nvcc,
                    seed,
                    n,
                    *key,
                    calls,
                    arm,
                    *[f"{median(x):.7f}" for x in (base, after)],
                    *[f"{pct(x):.5f}" for x in (base, alternate)],
                    sum(x > y for x, y in zip(forced, after)),
                    1,
                ]
            )
