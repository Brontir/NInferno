"""Validate all shapes, exactness markers and timing pairs and emit per-cell LF CSV."""

import csv, sys, json, tarfile, hashlib, math, re
from statistics import median
from pathlib import Path
from collections import Counter, defaultdict

root = Path(__file__).parent
records = json.loads((root / "runs.json").read_text())
arms = {
    "g64": "two fill page lane fma mask",
    "gproof": "two fill page lane",
    "gfinal": "two fill page lane",
    "e4": "fma fill page split both native",
    "e4grid": "pack fill page two split pair",
    "fproof": "split fill page actual",
}
targets = {"e4": "split", "e4grid": "two", "fproof": "actual"}


def check(ok, *context):
    if not ok:
        raise ValueError(context)


def inputs(kit, sms):
    proof = kit in ("gproof", "gfinal", "fproof")
    modes = [(1, 0), (4, 2)]
    if proof:
        modes += [(1, 2), (3, 1)]
        if kit != "gproof":
            modes.append((1, 1))
    data = {}
    logs = []
    for h in [2, 4]:
        for b, m in modes:
            a = arms[kit].split()
            if b != 1 or h != 2:
                a.remove("page")

            def marker(t, stress):
                label = (
                    f"H={h} B={b} "
                    + (f"M={m} " if proof else "")
                    + f"T={t} stress={stress}"
                )
                logs.append(f"{label} arms={len(a)} equal")
                if proof and (stress >= 4 or (stress == 0 and t in [17, 129])):
                    logs.append(f"CPU {label} match")

            for s in range(1, 9 if kit == "gfinal" else 5 if proof else 4):
                marker({1: 131, 2: 17, 3: 256}.get(s, 129), s)
            last = 2 * sms // (h * b)
            if proof:
                ts = {1, 4, 8, 17, 64, 127, 128, 129, 256, last, last + 1}
                if kit == "fproof":
                    ts |= {2, 9, 32, 80, 81}
                else:
                    ts.add(3)
                if b == 1 and m == 0:
                    ts |= {1024, 4096}
            else:
                ts = {8, 17, 64, 256, 1024, 4096}
                if kit == "g64":
                    ts |= {1, 4}
                if kit == "e4grid":
                    ts |= {1, 4, 32, 128, 4 * sms // (h * b), 4 * sms // (h * b) + 1}
                if b == 4:
                    ts = {t for t in ts if t <= 256}
            for t, pad in [(x, 0) for x in ts] + ([(17, 1), (129, 1)] if proof else []):
                marker(t, 4 if pad else 0)
                depth = 32 if t * b <= 64 else 16 if t * b <= 512 else 8 if proof else 4
                page = b == 1 and h == 2 and t >= 128
                narrow = not page and h * t >= 8 and h * t * b <= 2 * sms
                base = (
                    "page"
                    if page
                    else "two"
                    if narrow and kit.startswith("g")
                    else "fill"
                )
                admitted = not pad if kit.startswith("g") else narrow
                data[h, b, m, t, pad] = (a, depth, base, admitted)
    return data, Counter(logs)


def run():
    for kit in {x[0] for x in records}:
        with tarfile.open(root / "kits" / (kit + ".tgz")) as f:
            for row in f.extractfile("files.sha256").read().decode().splitlines():
                sig, name = row.split(maxsplit=1)
                check(
                    sig == hashlib.sha256(f.extractfile(name).read()).hexdigest(),
                    kit,
                    name,
                )
    keys = sorted({x for row in records for x in arms[row[0]].split()})
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        "kit gpu nvcc seed cycles sms h b kind t pad depth eligible base target before_us best_us after_us gain_pct best_pct trial_pct".split()
        + [k + "_us" for k in keys]
    )
    for kit, gpu, n, seed, nvcc in records:
        folder = root / "samples" / kit / gpu
        text = (folder / "test.log").read_text().strip()
        check(text.endswith("all fields equal") and "FAIL" not in text, folder)
        check(("BUILD cuda134" in text) == (nvcc == "13.4.59"), folder)
        sms = int(re.search(r"SMs=(\d+)", text)[1])
        cells, logs = inputs(kit, sms)
        seen = Counter(x for x in text.splitlines() if x.startswith(("H=", "CPU H=")))
        check(seen == logs, folder, seen - logs, logs - seen)
        turns = defaultdict(dict)
        for r in csv.DictReader((folder / "run.csv").open()):
            b = int(r["b"])
            cell = (
                int(r["h"]),
                b,
                int(r.get("kind", 2 if b > 1 else 0)),
                int(r["t"]),
                int(r.get("pad", 0)),
            )
            a, d, base, _ = cells[cell]
            check(r["base"] == base and d == int(r["depth"]), cell, r)
            j = int(r["turn"])
            u = float(r["us"])
            k = r["arm"]
            check(
                k in a
                and k not in turns[cell, j]
                and 0 <= j < 2 * n
                and u > 0
                and math.isfinite(u),
                cell,
                r,
            )
            turns[cell, j][k] = u
        for cell, (a, d, base, admit) in sorted(cells.items()):
            paired = []
            for j in range(0, n * 2, 2):
                x, y = turns[cell, j], turns[cell, j + 1]
                check(
                    set(x) == set(a) and list(x) == list(reversed(y)), folder, cell, j
                )
                paired.append({k: (x[k] + y[k]) / 2 for k in a})
            old = {"fill", "page", "two"} if kit.startswith("g") else {"fill", "page"}
            target = targets.get(kit, "lane")
            us = lambda k: median(z[k] for z in paired)
            best = lambda z: min(z[k] for k in old if k in z)
            ratio = lambda fn: 100 * (median(fn(z) / z[target] for z in paired) - 1)
            vals = [
                us(base),
                median(best(z) for z in paired),
                us(target),
                ratio(lambda z: z[base]),
                ratio(best),
                ratio(lambda z: min(z[k] for k in a if k != target)),
            ]
            writer.writerow(
                [
                    kit,
                    gpu,
                    nvcc,
                    seed,
                    n,
                    sms,
                    *cell,
                    d,
                    int(admit),
                    base,
                    target,
                    *[f"{x:.6f}" for x in vals],
                    *[f"{us(k):.6f}" if k in a else "" for k in keys],
                ]
            )


if __name__ == "__main__":
    run()
