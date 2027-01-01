"""Audit exact byte gates and all alternating pairs. Emit LF CSV on stdout."""

import csv, sys, json, math, hashlib, tarfile, re
from collections import defaultdict
from pathlib import Path
from statistics import median

root = Path(__file__).parent


def check(ok, *why):
    if not ok:
        raise ValueError(why)


def plan(stage, sms):
    cells = {}
    lines = []

    def case(q, k, t, x, v, stress=False):
        if stage == "short":
            arms = ["stock", "tile"]
            if not stress:
                arms += ["b256", "b512", "b1024", "p128", "p256", "p512", "p1024"]
        else:
            arms = ["stock", "warp", "pair", "four", "s8", "s16", "s32"]
            if not stress:
                arms += ["packed"]
        if not stress and q == 24:
            arms += ["lookup"]
        groups = (q + k + 7) // 8
        tiles = groups if q + k > 4 and groups * t <= 4 * sms else 0
        mask = 1 << arms.index("lookup") if "lookup" in arms else 0
        extra = f" groups={groups} tiles={tiles}" if stage == "short" else ""
        lines.append(
            f"q={q} k={k} t={t} axes={x} scaled={v} arms={len(arms)} mask={mask}{extra} equal"
        )
        if not stress:
            key = q, k, t, x, v
            check(key not in cells, key)
            cells[key] = (arms, mask, tiles, 12 if t <= 64 else 4 if t <= 576 else 1)

    def cases(q, k, x, v, ts):
        edge = 4 * sms // ((q + k + 7) // 8)
        for t in sorted(set(ts + [edge - 1, edge, edge + 1])):
            if t > 0:
                case(q, k, t, x, v)

    for x in (1, 3, 2):
        case(7, 3, 173, x, 0, True)
        if stage == "turn":
            if x != 2:
                case(16, 2, 37, x, 1, True)
            for t in [1, 4, 8, 17, 64, 256, 1024, 4096]:
                if x != 2:
                    case(24, 2, t, x, 0)
                if x == 1:
                    case(16, 2, t, x, 1)
                if x == 2:
                    case(12, 12, t, x, 0)
            for t in (1, 64, 1024):
                case(7, 0, t, x, 0)
        else:
            if x != 2:
                for _ in range(2):
                    case(16, 2, 37, x, 1, True)
                case(24, 2, 29, x, 0, True)
                cases(24, 2, x, 0, [1, 2, 4, 8, 16, 17, 32, 64, 256, 1024, 4096])
                cases(16, 2, x, 1, [1, 4, 17, 64, 512])
            else:
                cases(12, 12, x, 0, [1, 4, 17, 64, 256, 576])
            cases(7, 0, x, 0, [1, 4, 17, 64])
    if stage == "short":
        for q in (4, 5, 8, 9, 16, 32, 64):
            case(q, 0, 1, 1, 0)
            case(q, 0, 4 * sms // ((q + 7) // 8), 1, 0)
            case(q, 0, 17, 3, 1, True)
    return cells, lines


for kit in ("twist", "turn", "short"):
    with tarfile.open(root / "kits" / (kit + ".tgz")) as f:
        for line in f.extractfile("files.sha256").read().decode().splitlines():
            sig, name = line.split(maxsplit=1)
            check(
                sig == hashlib.sha256(f.extractfile(name).read()).hexdigest(), kit, name
            )
out = csv.writer(sys.stdout, lineterminator="\n")
out.writerow(
    "stage gpu nvcc seed cycles sms active q k t axes scaled calls arm before_us forced_us after_us gain_pct forced_pct lookup_us lookup_errors lookup_pct better".split()
)
runs = json.loads((root / "runs.json").read_text())
check(len({(v[0], v[1]) for v in runs}) == len(runs), "duplicate run")
for stage, gpu, n, seed, nvcc in runs:
    folder = root / "samples" / stage / gpu
    log = (folder / "test.log").read_text()
    rows = list(csv.DictReader((folder / "run.csv").open()))
    check(("BUILD cuda134" in log) == (nvcc == "13.4.59"), folder)
    if stage == "twist":
        check(
            not rows
            and "FAIL s8 differs at 163703 (inf vs 299076299051606071403356588563077529600.000000)"
            in log,
            folder,
        )
        continue
    check(log.endswith("all fields equal\n") and "FAIL" not in log, folder)
    sms = int(rows[0].get("sms", 0))
    check((sms > 0) == (stage == "short"), folder)
    cells, lines = plan(stage, sms)
    seen = [line for line in log.splitlines() if line.startswith("q=")]
    check(
        seen == lines,
        folder,
        "case list",
        [(a, b) for a, b in zip(seen, lines) if a != b][:3],
    )
    errors = [
        int(line.split("=")[-1])
        for line in log.splitlines()
        if line.startswith("alternative lookup errors=")
    ]
    check(
        all(e > 0 for e in errors)
        and len(errors) == sum("lookup" in v[0] for v in cells.values()),
        "unexpected lookup status",
    )
    errors = iter(errors)
    times = defaultdict(dict)
    for row in rows:
        key = tuple(int(row[k]) for k in "q k t axes scaled".split())
        arms, mask, tiles, calls = cells[key]
        i = int(row["turn"])
        u = float(row["us"])
        arm = row["arm"]
        check(
            int(row.get("sms", 0)) == sms
            and int(row.get("tiles", 0)) == tiles
            and int(row["mask"]) == mask
            and int(row["calls"]) == calls
            and arm in arms
            and 0 <= i < 2 * n
            and arm not in times[key, i]
            and math.isfinite(u)
            and u > 0,
            folder,
            row,
        )
        times[key, i][arm] = u
    for key, (arms, mask, tiles, calls) in cells.items():
        pairs = []
        for i in range(0, n * 2, 2):
            x, y = times[key, i], times[key, i + 1]
            check(set(x) == set(arms) and list(x) == list(reversed(y)), folder, key, i)
            pairs.append({a: (x[a] + y[a]) / 2 for a in arms})
        options = (
            ["stock", "packed"]
            if stage == "turn"
            else ["stock", "b256", "b512", "b1024", "p128", "p256", "p512", "p1024"]
        )
        lookup = next(errors) if mask else ""
        for arm in [a for a in arms if a not in options and a != "lookup"]:

            def time(names):
                return [min(x[k] for k in names) for x in pairs]

            base = time(["stock"])
            forced = time(options)
            after = time([arm])
            tab = time(["lookup"]) if mask else []

            def pct(u):
                return 100 * (median(x / y for x, y in zip(u, after)) - 1)

            out.writerow(
                [
                    stage,
                    gpu,
                    nvcc,
                    seed,
                    n,
                    sms,
                    int(tiles > 0) if stage == "short" else "",
                    *key,
                    calls,
                    arm,
                    *[f"{median(x):.6f}" for x in (base, forced, after)],
                    f"{pct(base):.4f}",
                    f"{pct(forced):.4f}",
                    f"{median(tab):.6f}" if tab else "",
                    lookup,
                    f"{pct(tab):.4f}" if tab else "",
                    sum(x > y for x, y in zip(forced, after)),
                ]
            )
