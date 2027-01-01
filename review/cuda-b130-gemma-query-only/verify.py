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


def arms(stage, d):
    names = ["stock", "gain"]
    if stage == "qpilot":
        names += ["early", "late", "transpose", "normal", "four"]
    else:
        names += ["eight", "four"]
    if d == 256:
        names.append("short")
    return names


def expected(stage, gpu, sms):
    cells = {}
    lines = []

    def case(d, h, t, pairs, pad, on, stress=False):
        a = arms(stage, d)
        lines.append(
            f"d={d} h={h} t={t} pairs={pairs} pad={pad} turn={on} arms={len(a)} equal"
        )
        if not stress:
            calls = 32 if t <= 64 else 8 if t <= 512 else 4 if stage == "qrot" else 3
            f = h // 4 <= sms // t
            if stage != "qpilot":
                check(h % 8 == 0 and h // 8 <= max(1, 3 * sms // t), d, h, t, sms)
            cells[d, h, t, pairs, on] = (a, calls, f)

    for on in (0, 1):
        case(256, 8, 33, 128, 0, on, True)
        case(512, 8, 17, 64, 0, on, True)
        case(256, 7 if stage == "qpilot" else 8, 41, 17, 24, on, True)
        case(512, 9 if stage == "qpilot" else 8, 17, 255, 8, on, True)
        if stage != "qpilot":
            for pairs in (1, 8, 15, 16, 31, 32, 63, 64, 65, 127, 128):
                case(256, 16, 4, pairs, 8, on, True)
                case(512, 16, 4, pairs, 16, on, True)
    widths = {
        "qpilot": [1, 8, 17, 64, 257, 1024, 4096],
        "qproof": [1, 4, 8, 13, 17, 32, 64, 257, 1024, 4096],
        "qrot": [1, 5, 16, 24, 64, 513, 4096],
    }
    for on in (0, 1) if gpu.startswith(("RTX_30", "RTX_20")) else (0,):
        for t in widths[stage]:
            case(256, 8, t, 128, 8 if stage == "qrot" else 0, on)
            case(512, 8, t, 64, 16 if stage == "qrot" else 0, on)
        if stage == "qproof":
            for h in (16, 24, 32):
                for t in (1, 8, 17):
                    if h // 8 > 3 * sms // t:
                        continue
                    case(256, h, t, 128, 24, on)
                    case(512, h, t, 64, 16, on)
    return cells, lines


for kit in ["qpilot", "qproof", "qrot"]:
    with tarfile.open(root / "kits" / (kit + ".tgz")) as f:
        for line in f.extractfile("files.sha256").read().decode().splitlines():
            sig, name = line.split(maxsplit=1)
            check(
                sig == hashlib.sha256(f.extractfile(name).read()).hexdigest(), kit, name
            )
out = csv.writer(sys.stdout, lineterminator="\n")
out.writerow(
    "stage gpu nvcc seed cycles d heads tokens pairs turned calls sms arm before_us forced_us after_us gain_pct forced_pct alternate_pct better exact".split()
)
check(len({(v[0], v[1]) for v in records}) == len(records), "duplicate input")
for stage, gpu, n, seed, nvcc in records:
    folder = root / "samples" / stage / gpu
    log = (folder / "test.log").read_text(encoding="utf-8")
    check(log.endswith("all fields equal\n") and "FAIL" not in log, folder)
    check(("BUILD cuda134" in log) == (nvcc == "13.4.59"), folder)
    rows = list(csv.DictReader((folder / "run.csv").open()))
    sms = int(rows[0].get("sms", 0))
    cells, lines = expected(stage, gpu, sms)
    check(
        [k for k in log.splitlines() if k.startswith("d=")] == lines,
        folder,
        "stress or coverage",
    )
    times = defaultdict(dict)
    for row in rows:
        key = tuple(int(row[k]) for k in ("d", "h", "t", "pairs", "turned"))
        a, calls, small = cells[key]
        i = int(row["turn"])
        u = float(row["us"])
        arm = row["arm"]
        check(
            arm in a
            and 0 <= i < 2 * n
            and arm not in times[key, i]
            and math.isfinite(u)
            and u > 0
            and int(row["calls"]) == calls,
            folder,
            row,
        )
        if stage != "qpilot":
            check(int(row["sms"]) == sms and int(row["four"]) == int(small), row)
        times[key, i][arm] = u
    for key, (a, calls, small) in cells.items():
        pairs = []
        for i in range(0, n * 2, 2):
            x, y = times[key, i], times[key, i + 1]
            check(set(x) == set(a) and list(x) == list(reversed(y)), folder, key, i)
            pairs.append({arm: (x[arm] + y[arm]) / 2 for arm in a})
        options = ["stock", "gain"] + (["short"] if key[0] == 256 else [])
        for arm in (
            [k for k in a if k not in options]
            if stage == "qpilot"
            else ["four" if small else "eight"]
        ):
            trial = [k for k in a if k not in options and k != arm]
            us = lambda k: median(z[k] for z in pairs)
            best = lambda z: min(z[k] for k in options)

            def ratio(keys):
                return 100 * (
                    median(min(z[k] for k in keys) / z[arm] for z in pairs) - 1
                )

            nums = [
                us("stock"),
                median(map(best, pairs)),
                us(arm),
                ratio(["stock"]),
                ratio(options),
                ratio(trial),
            ]
            out.writerow(
                [
                    stage,
                    gpu,
                    nvcc,
                    seed,
                    n,
                    *key,
                    calls,
                    sms,
                    arm,
                    *[f"{x:.6f}" for x in nums],
                    sum(best(z) > z[arm] for z in pairs),
                    1,
                ]
            )
