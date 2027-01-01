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

    def case(bank, k, t, count, chain=0, stress=False):
        use = int(k >= 8192 and t >= 2 * sms)
        ext = f" chain={chain} sms={sms} use={use}" if stage == "hold" else ""
        lines.append(f"id={bank} K={k} t={t} count={count}{ext} equal")
        if not stress:
            key = bank, k, t, count, chain
            check(key not in cells, key)
            cells[key] = (arms, use, 6 if t <= 128 else 2)

    if stage == "cross":
        arms = "stock pair w2 w4 w8 x2 x4 r4".split()
        for k in (6144, 8192, 10240, 12288):
            case(-1, k, 17, 1, stress=True)
        for t in (1, 8, 17, 64, 128, 255, 256, 257, 512, 768, 1024, 2048, 4096):
            case(0, 10240, t, 2)
        for t in (256, 512, 1024):
            case(-1, 8192, t, 1)
    else:
        arms = ["stock", "pair", "tile"]
        for k in (2048, 6144, 8192, 10240, 12288):
            for t in (1, 2, 3, 4, 17, 2 * sms + 1):
                case(-1, k, t, 1, 1, True)
        for mode in (0, 1):
            widths = {
                17,
                128,
                255,
                256,
                257,
                512,
                1024,
                2048,
                4095,
                4096,
                *range(2 * sms - 1, 2 * sms + 4),
            }
            for t in sorted(widths):
                case(2, 10240, t, 2, mode)
            for k in (6144, 8192, 12288):
                for t in (2 * sms, 2 * sms + 1, 512, 1024):
                    case(-1, k, t, 1, mode)
    return cells, lines


for kit in ("cross", "hold"):
    with tarfile.open(root / "kits" / (kit + ".tgz")) as f:
        for line in f.extractfile("files.sha256").read().decode().splitlines():
            sig, name = line.split(maxsplit=1)
            check(
                sig == hashlib.sha256(f.extractfile(name).read()).hexdigest(), kit, name
            )
out = csv.writer(sys.stdout, lineterminator="\n")
out.writerow(
    "stage gpu nvcc seed cycles sms use id K t count calls chain arm before_us pair_us best_us after_us gain_pct best_pct better".split()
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
    check((sms > 0) == (stage == "hold"), folder)
    cells, lines = plan(stage, sms)
    seen = [line for line in log.splitlines() if line.startswith("id=")]
    check(
        seen == lines,
        folder,
        "case list",
        [(a, b) for a, b in zip(seen, lines) if a != b][:3],
    )
    times = defaultdict(dict)
    for row in rows:
        key = tuple(int(row.get(k, 0)) for k in "id K t count chain".split())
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
    for (bank, k, t, count, chain), (arms, use, calls) in cells.items():
        pairs = []
        for i in range(0, n * 2, 2):
            key = bank, k, t, count, chain
            x, y = times[key, i], times[key, i + 1]
            check(set(x) == set(arms) and list(x) == list(reversed(y)), folder, key, i)
            pairs.append({a: (x[a] + y[a]) / 2 for a in arms})

        def values(arm):
            return [z[arm] for z in pairs]

        stock = values("stock")
        pair = values("pair")
        best = [min(z["stock"], z["pair"]) for z in pairs]
        for arm in arms[2:]:
            post = values(arm)

            def pct(u):
                return 100 * (median(x / y for x, y in zip(u, post)) - 1)

            out.writerow(
                [
                    stage,
                    gpu,
                    nvcc,
                    seed,
                    n,
                    sms if sms else "",
                    use if sms else "",
                    bank,
                    k,
                    t,
                    count,
                    calls,
                    chain,
                    arm,
                    *[f"{median(arr):.6f}" for arr in (stock, pair, best, post)],
                    f"{pct(stock):.5f}",
                    f"{pct(best):.5f}",
                    sum(x > y for x, y in zip(best, post)),
                ]
            )
