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
    arms = ["separate", "append", "paired", "paired_cache"] + (
        [] if stage == "stripe" else ["direct", "solo"]
    )

    def case(t, b, h, g, full, paged, stress=False):
        n = t * b
        lines.append(f"n={n} b={b} h={h} g={g} full={full} paged={paged} bytes equal")
        if not stress:
            calls = (
                (24 if n <= 128 else 8 if n < 1024 else 3) if stage == "stripe" else 1
            )
            cells[t, b, h, g, full, paged] = arms, calls

    grids = {
        "stripe": ([8, 32, 128, 129, 256, 512, 1024, 4096], [8, 129]),
        "direct": ([128, 129, 192, 256, 512, 768, 1024, 2048, 4096], [33, 129]),
        "gains": ([128, 129, 145, 256, 512, 1024, 2048, 4096], [33, 129, 512]),
    }
    for full in (0, 1):
        for paged in (0, 1):
            case(39, 2, 7, 3, full, paged, True)
            if stage == "gains":
                for t, b, h, g in [(65, 2, 15, 5), (72, 2, 32, 16), (81, 3, 6, 2)]:
                    case(t, b, h, g, full, paged, True)
            case(33, 3, 24, 8, full, paged, True)
            for batch, ts in zip([1, 4], grids[stage]):
                for t in ts:
                    case(t, batch, 24, 8, full, paged)
    return cells, lines


for kit in ("stripe", "direct", "gains"):
    with tarfile.open(root / "kits" / (kit + ".tgz")) as f:
        for line in f.extractfile("files.sha256").read().decode().splitlines():
            sig, name = line.split(maxsplit=1)
            check(
                sig == hashlib.sha256(f.extractfile(name).read()).hexdigest(), kit, name
            )
out = csv.writer(sys.stdout, lineterminator="\n")
out.writerow(
    "stage gpu nvcc seed cycles t b h g full paged calls arm before_us forced_us after_us gain_pct forced_pct alternate_pct better exact".split()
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
        [k for k in log.splitlines() if k.startswith("n=")] == lines,
        folder,
        "case coverage",
    )
    times = defaultdict(dict)
    for row in rows:
        key = tuple(int(row[k]) for k in "t b h g full paged".split())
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
        options = ["separate", "append"]
        for arm in [k for k in arms if k not in options]:
            trials = [k for k in arms if k not in options and k != arm] or options

            def time(names):
                return [min(x[k] for k in names) for x in pairs]

            base = time(["append" if key[0] * key[1] <= 128 else "separate"])
            forced = time(options)
            after = time([arm])
            alternate = time(trials)

            def pct(u):
                return 100 * (median(x / y for x, y in zip(u, after)) - 1)

            out.writerow(
                [
                    stage,
                    gpu,
                    nvcc,
                    seed,
                    n,
                    *key,
                    calls,
                    arm,
                    *[f"{median(x):.7f}" for x in (base, forced, after)],
                    *[f"{pct(x):.5f}" for x in (base, forced, alternate)],
                    sum(x > y for x, y in zip(forced, after)),
                    1,
                ]
            )
