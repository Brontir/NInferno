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

    def case(k, v, ks, vs, l, h, b, m):
        active = {
            0: b,
            1: sum(i % 3 == (b - 1) % 3 for i in range(b)),
            2: 0,
            3: b,
            4: 1,
            5: 1,
        }[m]
        lines.append(
            f"{k}:{v}:{ks}:{vs} layers={l} h={h} batch={b} mode={m} active={active} equal"
        )
        if m == 3:
            return
        names = ["stock", "constant", "mapped"]
        if stage == "tiled":
            names.append("tiled")
        if stage != "move" and b <= 32:
            names.append("short")
        cells[k, v, ks, vs, l, h, b, m, active] = names

    modes = {"move": [0, 1, 2], "short": [0, 1, 2, 4], "tiled": [0, 1, 2, 4, 5]}
    for b in [1, 2, 4, 8, 16] if stage == "move" else [4, 8]:
        for m in modes[stage]:
            if b == 1 and m == 1:
                continue
            case(512, 512, 0, 0, 10, 2, b, m)
            case(256, 256, 8, 8, 16, 4, b, m)
            case(256, 128, 2, 16, 8, 2, b, m)
            if stage != "move":
                case(256, 256, 0, 0, 12, 4, b, m)
                case(128, 128, 4, 4, 12, 4, b, m)
                case(256, 256, 2, 2, 10, 2, b, m)
                case(128, 128, 16, 16, 16, 4, b, m)
    extra = {
        "move": [3, 17, 33, 64, 65],
        "short": [5, 6, 7, 9, 16, 31, 32],
        "tiled": [5, 6, 7, 9, 16, 31, 32, 33, 64, 65],
    }
    for b in extra[stage]:
        case(256, 256, 0, 0, 3, 7, b, 3)
        case(128, 128, 4, 4, 3, 5, b, 3)
        case(256, 256, 2, 2, 3, 3, b, 3)
        case(128, 128, 16, 16, 3, 17, b, 3)
        case(512, 512, 0, 0, 2, 9, b, 3)
        case(256, 256, 8, 8, 1, 11, b, 3)
        case(256, 128, 2, 16, 1, 1, b, 3)
        case(256, 128, 2, 16, 2, 5, b, 1)
        if stage == "tiled":
            if b <= 8:
                case(512, 512, 0, 0, 10, 2, b, 0)
                case(256, 256, 2, 2, 12, 4, b, 2)
                case(256, 256, 8, 8, 16, 4, b, 4)
            if b == 33:
                case(512, 512, 0, 0, 1, 17, b, 0)
                case(128, 128, 4, 4, 2, 17, b, 0)
                case(128, 128, 16, 16, 2, 7, b, 5)
    return cells, lines


for kit in ["move", "short", "tiled"]:
    with tarfile.open(root / "kits" / (kit + ".tgz")) as f:
        for line in f.extractfile("files.sha256").read().decode().splitlines():
            sig, name = line.split(maxsplit=1)
            check(
                sig == hashlib.sha256(f.extractfile(name).read()).hexdigest(), kit, name
            )
out = csv.writer(sys.stdout, lineterminator="\n")
out.writerow(
    "stage gpu nvcc seed cycles k v ks vs layers heads batch mode active calls arm before_us forced_us after_us gain_pct forced_pct alternate_pct better exact".split()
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
        [k for k in log.splitlines() if k[:1].isdigit() and " layers=" in k] == lines,
        folder,
        "case coverage",
    )
    times = defaultdict(dict)
    for row in rows:
        key = tuple(
            int(row[k]) for k in "k v ks vs layers heads batch mode active".split()
        )
        i = int(row["turn"])
        u = float(row["us"])
        arm = row["arm"]
        check(
            arm in cells[key]
            and 0 <= i < 2 * n
            and arm not in times[key, i]
            and math.isfinite(u)
            and u > 0
            and int(row["calls"]) == 48,
            folder,
            row,
        )
        times[key, i][arm] = u
    for key, arms in cells.items():
        pairs = []
        for i in range(0, n * 2, 2):
            x, y = times[key, i], times[key, i + 1]
            check(set(x) == set(arms) and list(x) == list(reversed(y)), folder, key, i)
            pairs.append({arm: (x[arm] + y[arm]) / 2 for arm in arms})
        options = ["stock", "constant"]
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
                    nvcc,
                    seed,
                    n,
                    *key,
                    48,
                    arm,
                    *[f"{median(x):.7f}" for x in (base, forced, after)],
                    *[f"{pct(x):.5f}" for x in (base, forced, alternate)],
                    sum(x > y for x, y in zip(forced, after)),
                    1,
                ]
            )
