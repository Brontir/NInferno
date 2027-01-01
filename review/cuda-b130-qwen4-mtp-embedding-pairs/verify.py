"""Audit every control, buffer and mirrored timing pair. Emit LF CSV on stdout."""

import csv, sys, json, math, hashlib, tarfile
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
    if stage == "stems":
        ts = [1, 2, 4, 8, 16, 32, 64, 128, 256, 257, 384, 512]
        arms = ["stream", "stock", "fix", "tile", "scalar", "twin", "four"]
    else:
        ts = (
            [
                1,
                2,
                3,
                4,
                5,
                7,
                8,
                12,
                16,
                24,
                32,
                64,
                128,
                255,
                256,
                257,
                320,
                384,
                448,
                511,
                512,
                513,
            ]
            if stage == "packet6"
            else [1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 20, 24, 32, 64, 128, 256, 257]
        )
        ts = sorted(
            set(ts + [t for t in (sms // 6 - 1, sms // 6, sms // 6 + 1) if t > 0])
        )
        arms = ["stream", "stock", "pair", "single", "cached"]

    def case(h, t, count, stress=False):
        cap = 512 if stage == "packet6" else 256
        use = 0 if t > cap else 2 if t * 6 <= sms else 3
        extra = f" sms={sms} use={use}" if stage != "stems" else ""
        lines.append(f"h={h} t={t} count={count}{extra} equal")
        if not stress:
            key = h, t, count
            check(key not in cells, key)
            cells[key] = (
                arms,
                use,
                12 if t <= 32 else 2 if stage == "stems" and t > 128 else 4,
            )

    for h in (2048, 2560):
        case(h, 17, 1, True)
        for t in ts:
            case(h, t, 1)
            if stage != "stems":
                case(h, t, 6 if t <= 32 else 4)
    return cells, lines


for kit in ("stems", "packet6", "final6"):
    with tarfile.open(root / "kits" / (kit + ".tgz")) as f:
        for line in f.extractfile("files.sha256").read().decode().splitlines():
            sig, name = line.split(maxsplit=1)
            check(
                sig == hashlib.sha256(f.extractfile(name).read()).hexdigest(), kit, name
            )
out = csv.writer(sys.stdout, lineterminator="\n")
out.writerow(
    "stage gpu nvcc seed cycles sms use h t count calls arm before_us forced_us retired_us after_us gain_pct forced_pct full_pct better".split()
)
runs = json.loads((root / "runs.json").read_text())
check(len({(v[0], v[1]) for v in runs}) == len(runs), "duplicate run")
for stage, gpu, n, seed, nvcc in runs:
    folder = root / "samples" / stage / gpu
    log = (folder / "test.log").read_text()
    rows = list(csv.DictReader((folder / "run.csv").open()))
    check(("BUILD cuda134" in log) == (nvcc == "13.4.59"), folder)
    check(log.endswith("all fields equal\n") and "FAIL" not in log, folder)
    sms = int(rows[0].get("sms", 0))
    check((sms > 0) == (stage != "stems"), folder)
    cells, lines = plan(stage, sms)
    seen = [line for line in log.splitlines() if line.startswith("h=")]
    check(
        seen == lines,
        folder,
        "case list",
        [(a, b) for a, b in zip(seen, lines) if a != b][:3],
    )
    times = defaultdict(dict)
    for row in rows:
        key = tuple(int(row[k]) for k in "h t count".split())
        arms, use, calls = cells[key]
        i = int(row["turn"])
        u = float(row["us"])
        arm = row["arm"]
        check(
            int(row.get("sms", 0)) == sms
            and int(row.get("use", use)) == use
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
    for (h, t, count), (arms, use, calls) in cells.items():
        pairs = []
        for i in range(0, n * 2, 2):
            key = h, t, count
            x, y = times[key, i], times[key, i + 1]
            check(set(x) == set(arms) and list(x) == list(reversed(y)), folder, key, i)
            pairs.append({a: (x[a] + y[a]) / 2 for a in arms})
        options = ["stock", "stream"]
        old = ["cached"] if "cached" in arms else []
        for arm in [a for a in arms if a not in ["stream", "cached"]]:

            def time(names):
                return [min(x[k] for k in names) for x in pairs]

            base = time(["stock" if t <= 256 else "stream"])
            forced = time(options)
            after = time([arm])
            full = time(options + old)

            def pct(u):
                return 100 * (median(x / y for x, y in zip(u, after)) - 1)

            out.writerow(
                [
                    stage,
                    gpu,
                    nvcc,
                    seed + (7 if count > 1 else 0),
                    n,
                    sms,
                    use if sms else "",
                    h,
                    t,
                    count,
                    calls,
                    arm,
                    f"{median(base):.6f}",
                    f"{median(forced):.6f}",
                    f"{median(time(old)):.6f}" if old else "",
                    f"{median(after):.6f}",
                    f"{pct(base):.4f}",
                    f"{pct(forced):.4f}",
                    f"{pct(full):.4f}",
                    sum(x > y for x, y in zip(full, after)),
                ]
            )
