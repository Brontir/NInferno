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


def expected(stage, sms):
    cells = {}
    lines = []
    arms = ["stock", "generic", "reload", "held", "four", "eight"]

    def case(d, h, t, p, stress=False):
        stride = d * h * (3 if p else 1) + (3 if stress else 0)
        lines.append(f"d={d} h={h} t={t} pack={p} stride={stride} equal")
        if not stress:
            key = d, h, t, p
            check(key not in cells, key)
            cells[key] = arms, (16 if t <= 576 else 4) if stage == "axial" else 4

    for p in (0, 1):
        case(64, 7, 152, p, True)
        case(72, 15, 68, p, True)
        if stage == "brace":
            for d, h in ((64, 7), (72, 15)):
                limit = (16 * sms + h - 1) // h
                for t in (limit - 1, limit, limit + 1, 576):
                    case(d, h, t, p)
        for t in (
            (9, 144, 576, 1296, 2304, 4096)
            if stage == "axial"
            else (9, 36, 81, 144, 225, 324, 576, 900, 1296, 1764, 2304, 4096)
        ):
            case(64, 12, t, p)
            case(72, 16, t, p)
    return cells, lines


for kit in ("axial", "brace"):
    with tarfile.open(root / "kits" / (kit + ".tgz")) as f:
        for line in f.extractfile("files.sha256").read().decode().splitlines():
            sig, name = line.split(maxsplit=1)
            check(
                sig == hashlib.sha256(f.extractfile(name).read()).hexdigest(), kit, name
            )
out = csv.writer(sys.stdout, lineterminator="\n")
out.writerow(
    "stage gpu nvcc seed cycles sms active d h t packed calls arm before_us forced_us after_us gain_pct forced_pct alternate_pct better exact".split()
)
check(len({(v[0], v[1]) for v in records}) == len(records), "duplicate input")
for stage, gpu, n, seed, nvcc in records:
    folder = root / "samples" / stage / gpu
    log = (folder / "test.log").read_text(encoding="utf-8")
    check(log.endswith("all fields equal\n") and "FAIL" not in log, folder)
    check(("BUILD cuda134" in log) == (nvcc == "13.4.59"), folder)
    rows = list(csv.DictReader((folder / "run.csv").open()))
    sm = [int(k[4:]) for k in log.splitlines() if k.startswith("sms=")]
    check((len(sm) == 1 and sm[0] > 0) if stage == "brace" else not sm, folder)
    sms = sm[0] if sm else 0
    cells, lines = expected(stage, sms)
    check(
        [k for k in log.splitlines() if k.startswith("d=")] == lines,
        folder,
        "case coverage",
    )
    times = defaultdict(dict)
    for row in rows:
        key = tuple(int(row[k]) for k in "d h t packed".split())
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
        options = ["stock", "generic"]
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
                    sms or "",
                    int(key[1] * key[2] >= 16 * sms) if sms else "",
                    *key,
                    calls,
                    arm,
                    *[f"{median(x):.7f}" for x in (base, forced, after)],
                    *[f"{pct(x):.5f}" for x in (base, forced, alternate)],
                    sum(x > y for x, y in zip(forced, after)),
                    1,
                ]
            )
