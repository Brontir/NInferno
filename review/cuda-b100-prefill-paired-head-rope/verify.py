"""Validate all logged cells, round directions, and exactness markers. Emit paired medians as LF CSV."""

import csv
from collections import Counter, defaultdict
from statistics import median
import json, math, sys, re, hashlib, tarfile
from pathlib import Path

ROOT = Path(__file__).parent
ARMS = {
    "promo": "split stock ded3 ded4 dedB ded9 same4 sameB".split(),
    "dual": "split stock flat dual4 dual8".split(),
    "bound": "split stock ded dual8 actual".split(),
}
QK = ((16, 2), (24, 4), (8, 2), (16, 4), (32, 2))


def require(condition, *context):
    if not condition:
        raise ValueError(context)


def check():
    for kit in ARMS:
        with tarfile.open(ROOT / "kits" / (kit + ".tgz")) as f:
            for row in f.extractfile("files.sha256").read().decode().splitlines():
                sig, key = row.split(maxsplit=1)
                require(
                    sig == hashlib.sha256(f.extractfile(key).read()).hexdigest(),
                    kit,
                    key,
                )
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(
        "kit gpu nvcc seed cycles q k t cold depth L2_MiB last eligible candidate baseline before_us split_us stock_us best_us after_us gain_pct best_pct experimental_pct".split()
        + sorted(set(sum(ARMS.values(), [])) - {"split", "stock"})
    )
    for kit, gpu, n, seed, nvcc in json.loads((ROOT / "runs.json").read_text()):
        p = ROOT / "samples" / kit / gpu
        arms = ARMS[kit]
        log = (p / "test.log").read_text().strip()
        require(log.endswith("all fields equal") and "FAIL" not in log, p)
        require(("BUILD cuda134" in log) == (nvcc == "13.4.59"), p)
        L = 0 if kit == "promo" else int(re.search(r"L2=(\d+) bytes", log)[1])
        lengths = {}
        stress = []
        for q, k in QK[:2] if kit == "promo" else QK:
            last = max(256, L // 4 // 1024 // (q + k))
            if kit == "promo":
                ts = {1, 4, 16, 64, 128, 256, 512, 1024, 4096}
            elif kit == "dual":
                ts = {64, 256, 257, 512, 1024, 2048, 4096}
            else:
                ts = {256, 257, 512, 1024, 4096, last, last + 1, (256 + last) // 2}
            stress.extend((q, k, t) for t in ([17, 257] if kit == "bound" else [17]))
            for t in ts:
                lengths[q, k, t] = last
        expected = Counter(
            f"Q={q} K={k} T={t} arms={len(arms)} equal"
            for q, k, t in [*lengths, *stress]
        )
        require(
            Counter(row for row in log.splitlines() if row.startswith("Q="))
            == expected,
            p,
        )
        lines = defaultdict(dict)
        for row in csv.DictReader((p / "run.csv").open()):
            q, k, t, turn, depth = map(
                int, (row[x] for x in ("q", "k", "t", "turn", "depth"))
            )
            cold = int(row.get("cold", 0))
            arm = row["arm"]
            us = float(row["us"])
            require(
                (q, k, t) in lengths
                and 0 <= turn < 2 * n
                and cold in range(1 if kit == "promo" else 2),
                p,
                row,
            )
            require(
                depth == (1 if cold else 24 if t <= 64 else 8 if t <= 512 else 2),
                p,
                row,
            )
            bucket = lines[q, k, t, cold, turn]
            require(
                arm in arms and arm not in bucket and math.isfinite(us) and us > 0,
                p,
                row,
            )
            bucket[arm] = us
        for (q, k, t), last in sorted(lengths.items()):
            for cold in range(1 if kit == "promo" else 2):
                averages = []
                for turn in range(0, n * 2, 2):
                    a, b = [lines[q, k, t, cold, j] for j in [turn, turn + 1]]
                    require(
                        set(a) == set(arms) and list(a) == list(reversed(b)),
                        p,
                        q,
                        k,
                        t,
                        cold,
                        turn,
                    )
                    averages.append({x: (a[x] + b[x]) / 2 for x in arms})

                def med(fn):
                    return median(fn(a) for a in averages)

                def us(x):
                    return med(lambda a: a[x])

                before = "stock" if t <= 256 else "split"
                best = lambda a: min(a["stock"], a["split"])
                after = {"promo": "dedB", "dual": "dual4", "bound": "actual"}[kit]

                def ratio(fn):
                    return 100 * (med(lambda a: fn(a) / a[after]) - 1)

                vals = [
                    us(before),
                    us("split"),
                    us("stock"),
                    med(best),
                    us(after),
                    ratio(lambda a: a[before]),
                    ratio(best),
                    ratio(lambda a: min(v for k, v in a.items() if k != after)),
                ]
                by_arm = [
                    f"{us(x):.6f}" if x in arms else ""
                    for x in sorted(set(sum(ARMS.values(), [])) - {"split", "stock"})
                ]
                w.writerow(
                    [
                        kit,
                        gpu,
                        nvcc,
                        seed,
                        n,
                        q,
                        k,
                        t,
                        cold,
                        1 if cold else 24 if t <= 64 else 8 if t <= 512 else 2,
                        L >> 20,
                        last,
                        int(256 < t <= last),
                        after,
                        before,
                        *[f"{v:.6f}" for v in vals],
                        *by_arm,
                    ]
                )


if __name__ == "__main__":
    check()
