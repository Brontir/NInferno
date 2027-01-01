"""Check the prompt-kernel experiment and emit reproducible paired cell timings."""

from pathlib import Path
import csv
import tarfile
import sys
import hashlib
import re
import json
import math
from collections import defaultdict
from statistics import median

root = Path(__file__).parent
arms = {
    "kit": ["stock64", "stock128", "half", "half_ahead", "compact", "compact_ahead"],
    "proof": ["stock64", "stock128", "candidate"],
}
work = {
    "kit": [
        (3, 1024, 4096),
        (3, 2048, 8192),
        (3, 4096, 0),
        (3, 4096, 16384),
        (3, 4096, 28672),
    ],
    "proof": [
        (3, 1024, 5001),
        (3, 2048, 8191),
        (3, 4096, 0),
        (3, 4096, 12288),
        (3, 4096, 28672),
        (3, 4095, 19873),
    ]
    + [(g, 4096, 12288) for g in (1, 2, 4)],
}
extra = {
    "kit": [(3, 1, t, p) for t, p in [(32, 0), (53, 2171), (129, 8273)]],
    "proof": [
        (g, b, t, p)
        for g in range(1, 5)
        for t, p, b in [(32, 0, 1), (43, 63, 2), (257, 1027, 2), (1025, 1087, 1)]
    ],
}


for data in [arms, work, extra]:
    data["proof2"] = data["proof"]
arms["abba"] = arms["proof"]
work["abba"] = [(3, 4096, p) for p in (0, 12288, 28672)]
extra["abba"] = []


def demand(ok, *info):
    if not ok:
        raise ValueError(info)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def validate_files():
    sums = root / "SHA256SUMS"
    if sums.exists():
        for line in sums.read_text().splitlines():
            h, n = line.split("  ", 1)
            demand(digest((root / n).read_bytes()) == h, n)
    for kit in arms:
        with tarfile.open(root / "kits" / (kit + ".tgz")) as f:
            names = f.getnames()
            demand(
                all(
                    i.isfile()
                    and not i.name.startswith("/")
                    and ".." not in i.name
                    and not i.name.endswith(".bin")
                    for i in f
                ),
                kit,
            )
            files = f.extractfile("files.sha256").read().decode().splitlines()
            demand(len(names) == len(files) + 1, kit)
            for line in files:
                h, n = line.split("  ", 1)
                demand(digest(f.extractfile(n).read()) == h, n)
            manifest = (
                root
                / "headers"
                / ("public" if kit == "kit" else "public14")
                / "manifest.json"
            ).read_bytes()
            info = json.loads(manifest)
            weights = "".join(
                part["sha256"] + "  " + part["file"] + "\n" for part in info["ranges"]
            )
            demand(weights == f.extractfile("weights.sha256").read().decode(), kit)
            if kit == "proof":
                holdout = {
                    n: f.extractfile(n).read()
                    for n in names
                    if n not in ("candidate.cuh", "files.sha256")
                }
            if kit == "proof2":
                demand(
                    holdout
                    == {
                        n: f.extractfile(n).read()
                        for n in names
                        if n not in ("candidate.cuh", "files.sha256")
                    },
                    kit,
                )
            if kit == "proof2":
                current = {
                    n: f.extractfile(n).read()
                    for n in names
                    if n not in ("main.cu", "files.sha256")
                }
            if kit == "abba":
                demand(
                    current
                    == {
                        n: f.extractfile(n).read()
                        for n in names
                        if n not in ("main.cu", "files.sha256")
                    },
                    kit,
                )
            stock = f.extractfile("stock.cuh").read()
            if kit == "kit":
                baseline = stock
            else:
                demand(
                    stock.replace(b"ops::detail::baseline {", b"ops::detail {")
                    == baseline,
                    kit,
                )
    checks = root / "windows.csv"
    if checks.exists():
        seen = set()
        for row in csv.DictReader(checks.open()):
            key = tuple(row[k] for k in ("nvcc", "arch", "g", "warps", "pair"))
            demand(key not in seen, key)
            seen.add(key)
            demand(
                int(row["same_text"])
                == (row["actual_sha256"] == row["reference_sha256"]),
                key,
            )
            demand(int(row["same_text"]), key)
        demand(len(seen) == 104, "expected 104 device text comparisons")


def paged(kit, t, p, w):
    return int(
        w == 0
        if kit != "kit"
        else ((t, p) in [(53, 2171), (1024, 4096), (4096, 16384)])
    )


def choices(kit, g):
    cols = ((32 + (15 + g - 1) // g + 7) // 8) * 8
    return dict(
        stock64=32768 + 4 * 16 * cols * 4,
        stock128=32768 + 8 * 16 * (cols + 32) * 4,
        candidate=65536 + 8 * 16 * cols * 4,
        half=86016,
        half_ahead=86016,
        compact=101376,
        compact_ahead=101376,
    )


def cases(kit, gpu, rounds, seed, cuda):
    folder = root / "samples" / kit / gpu
    log = (folder / "test.log").read_text()
    raw = list(csv.DictReader((folder / "run.csv").open()))
    demand(
        log.strip().endswith("all eligible calls complete")
        and "UNEQUAL" not in log
        and "FAIL:" not in log,
        folder,
    )
    if "BUILD cuda134" in log:
        demand(cuda == "13.4.59" and "V13.4.59" in log, folder)
    sms = int(raw[0]["sms"])
    tests = set()
    if kit == "kit":
        for fields in re.findall(
            r"^T=(\d+) P=(\d+) W=(\d+) pages=(\d+) wide=(\d+) bytes=(\d+) matches=(\d+)/(\d+)$",
            log,
            re.M,
        ):
            t, p, w, pg, wide, n, passed, total = map(int, fields)
            demand(
                wide == 8 * ((3 * t + 127) // 128)
                and n == 2 * t * 24 * 128
                and passed == total == 6
                and pg == paged(kit, t, p, w),
                fields,
            )
            tests.add((3, 1, t, p, w))
    else:
        for fields in re.findall(
            r"^G=(\d+) B=(\d+) T=(\d+) P=(\d+) W=(\d+) pages=(\d+) wide=(\d+) sms=(\d+) route=(\d+) bytes=(\d+) equal$",
            log,
            re.M,
        ):
            g, b, t, p, w, pg, wide, sm, route, n = map(int, fields)
            demand(
                sm == sms
                and wide == b * 8 * ((g * t + 127) // 128)
                and n == 2 * b * t * 8 * g * 128
                and route == (128 if wide >= sms else 64)
                and pg == paged(kit, t, p, w),
                fields,
            )
            tests.add((g, b, t, p, w))
    expected = {(g, 1, t, p, w) for g, t, p in work[kit] for w in (0, 1024)}
    demand(
        tests
        == expected | {(g, b, t, p, w) for g, b, t, p in extra[kit] for w in (0, 1024)},
        kit,
        gpu,
        tests,
    )
    stats = {}
    pairs = defaultdict(lambda: defaultdict(dict))
    for r in raw:
        t, p, w, pg, wide, j = (
            int(r[x]) for x in "t prior window paged wide turn".split()
        )
        a = r["arm"]
        g = int(r.get("group", 3))
        time = float(r["us"])
        c = g, 1, t, p, w
        demand(
            a in arms[kit]
            and pg == paged(kit, t, p, w)
            and int(r["sms"]) == sms
            and wide >= sms
            and wide == 8 * ((t * g + 127) // 128)
            and math.isfinite(time)
            and time > 0
            and j not in pairs[c][a],
            r,
        )
        pairs[c][a][j] = time
        prop = (r["smem"], r["regs"], r["local"])
        demand(
            int(prop[0]) == choices(kit, g)[a]
            and stats.setdefault((g, a), prop) == prop,
            prop,
        )
    demand(set(pairs) == expected, folder)
    for key, data in pairs.items():
        demand(set(data) == set(arms[kit]), folder, key)
        for a, v in data.items():
            n = rounds * (2 if kit == "abba" else 1)
            demand(set(v) == set(range(n)), folder, key, a)
            if kit == "abba":
                data[a] = {j: (v[2 * j] + v[2 * j + 1]) / 2 for j in range(rounds)}
    if kit == "abba":
        ordered = [
            (int(r["prior"]), int(r["window"]), int(r["turn"]), r["arm"]) for r in raw
        ]
        expected_order = [
            (p, w, j, a)
            for g, t, p in work[kit]
            for w in (0, 1024)
            for j in range(rounds * 2)
            for a in (arms[kit] if j % 2 == 0 else arms[kit][::-1])
        ]
        demand(ordered == expected_order, folder, "ABBA order")
    for g, t, p in work[kit]:
        both = [pairs[g, 1, t, p, w] for w in (0, 1024)]
        names = [
            min(("stock64", "stock128"), key=lambda a: median(data[a].values()))
            for data in both
        ]
        m = [median(both[k][names[k]].values()) for k in range(2)]
        share = 8 * m[0] / (8 * m[0] + 40 * m[1])
        metrics = [("full", (1, 0)), ("sliding", (0, 1))]
        if g == 3:
            metrics.append(("visits", (8, 40)))
        for mode, weights in metrics:
            used = [k for k in (0, 1) if weights[k]]

            def time(a, j):
                return sum(
                    weights[k] * both[k][a if a != "best" else names[k]][j]
                    for k in used
                )

            for a in arms[kit]:
                best = [time("best", j) for j in range(rounds)]
                lucky = [
                    sum(
                        weights[k] * min(both[k][s][j] for s in ("stock64", "stock128"))
                        for k in used
                    )
                    for j in range(rounds)
                ]
                stock = [time("stock128", j) for j in range(rounds)]
                test = [time(a, j) for j in range(rounds)]

                def gain(x):
                    return round(100 * (median(u / v for u, v in zip(x, test)) - 1), 4)

                yield dict(
                    kit=kit,
                    gpu=gpu,
                    nvcc=cuda,
                    sms=sms,
                    rounds=rounds,
                    seed=seed,
                    group=g,
                    t=t,
                    prior=p,
                    paged="+".join(str(paged(kit, t, p, 1024 * k)) for k in used),
                    scope=mode,
                    arm=a,
                    stock_us=round(median(stock), 4),
                    best_arm="+".join(names[k] for k in used),
                    best_us=round(median(best), 4),
                    arm_us=round(median(test), 4),
                    gain_stock=gain(stock),
                    gain_best=gain(best),
                    gain_min_per_turn=gain(lucky),
                    n_wins=sum(u > v for u, v in zip(best, test)),
                    full_share=round(100 * share, 3) if g == 3 else "",
                    smem=stats[g, a][0],
                    regs=stats[g, a][1],
                    local=stats[g, a][2],
                )


if __name__ == "__main__":
    validate_files()
    result = [
        r for run in json.loads((root / "runs.json").read_text()) for r in cases(*run)
    ]
    w = csv.DictWriter(
        sys.stdout, fieldnames=list(result[0].keys()), lineterminator="\n"
    )
    w.writeheader()
    w.writerows(result)
