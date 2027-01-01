"""Audit the raw trials offline, replay launch decisions and print one row per cell."""

import csv
import hashlib
import json
import math
import statistics
import sys
import tarfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
med = statistics.median


def check(valid, *info):
    if not valid:
        raise ValueError(info)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_artifacts():
    sums = ROOT / "SHA256SUMS"
    if sums.is_file():
        for line in sums.read_text().splitlines():
            expected, suffix = line.split("  ", 1)
            check(digest(ROOT / suffix) == expected, "hash", suffix)
    runs = json.loads((ROOT / "runs.json").read_text())
    for name, value in runs["kits"].items():
        f = ROOT / "kits" / (name + ".tgz")
        check(digest(f) == value, "archive", name)
        with tarfile.open(f) as t:
            files = {m.name: t.extractfile(m).read() for m in t if m.isfile()}
            sha = files.pop("files.sha256")
            amounts = dict(
                (item[1], item[0])
                for line in sha.decode().splitlines()
                if (item := line.split("  ", 1))
            )
            check(set(amounts) == set(files), "membership", name)
            for fn, data in files.items():
                check(hashlib.sha256(data).hexdigest() == amounts[fn], name, fn)
    return runs["runs"]


spec = {
    "wing": ("base", "repeat", "p64", "p128", "p256"),
    "zoom": ("base", "tree", "p128", "sp128", "sp256"),
    "audit": ("base", "tree", "packet", "sp128", "sp256"),
    "projection": ("base", "tree", "packet"),
}
layouts = ((1, 0, 8), (2, 0, 0), (1, 0, 0), (1, 1, 0), (2, 0, 16))
sms = {
    "RTX_3080": 68,
    "RTX_3090": 82,
    "RTX_4070_Ti": 60,
    "RTX_4090": 128,
    "RTX_5080": 84,
    "RTX_5070_Ti": 70,
    "RTX_5090": 170,
}


def quant_shapes(kit, gpu):
    production = kit == "audit"
    widths = (
        (13, 17, 25, 28, 32, 33, 40, 47, 48, 64, 96, 128, 160, 192, 224, 256)
        if production
        else (17, 28, 32, 47, 64, 96, 128, 256)
    )
    for lo in layouts:
        for k in (
            (768, 2048, 3072, 4096, 5120, 12288, 17408)
            if production
            else (2048, 4096, 5120, 12288, 17408)
        ):
            for t in widths:
                signals = (
                    sms[gpu] * 128 * ((t + 3) // 4) * 2
                    if production and 32 < t <= 48
                    else 0
                )
                yield k, t, k, *lo, signals
        for t in (32, 64, 128):
            yield 4096, t, 4160, *lo, 131072


def proj_shapes():
    for k, m in [(4096, 12288), (5120, 17408)]:
        for t in (28, 31, 32, 47, 64, 96, 128, 256, 512):
            yield "gate", m, k, t
            yield "store", 4096 if k == 4096 else 6144, k, t
            yield "add", k, m, t


def profile():
    live = set()
    with (ROOT / "profiles.csv").open() as f:
        rows = list(csv.DictReader(f))
    check(len(rows) == 8 * 17 * 112, "profiles")
    for x in rows:
        if int(x["live"]) and x["codec"] != "Nvfp4":
            live.add(
                (
                    x["gpu"],
                    *(
                        int(x[n])
                        for n in ["k", "tokens", "pair", "order", "mins", "parts"]
                    ),
                )
            )
    return live


def gain(x, y):
    return f"{100 * (med(a / b for a, b in zip(x, y)) - 1):.4f}"


def replay(gpu, op, m, k, t, r, l2):
    # For the six projection test matrices, the number of CTA cuts
    # exceeds the SM count, one block per SM in the tested shapes.
    initial = t
    plans = []
    direct = gpu.startswith("RTX_40") and k > 12288 and initial != 47
    while t:
        width = 32 if t > 48 else t
        columns = (width + 3) // 4 * 8
        tier = width
        if t > 48:
            last = 17 + (t - 17) % 32
            ordinary = (t - last) // 32
            cap = 8 if direct else max(1, l2 // (k // 256 * 64 * 290))
            tier = 32 * min(8, ordinary, cap)
        plans.append(f"{tier}x{sms[gpu]}c{columns}")
        t -= tier
    return "+".join(plans), int(not direct)


def audit(run, live):
    kit, gpu = run["kit"], run["gpu"]
    p = ROOT / "samples" / run["run"] / gpu
    projection = kit == "projection"
    log = (p / "test.log").read_text()
    if projection:
        check(
            log.rstrip().endswith(
                "all held signals restored, canaries intact and outputs identical"
            ),
            "projection",
            p,
        )
        for k in (4096, 5120, 17408):
            for t in (29, 31, 32, 47, 64, 96, 256):
                check(
                    log.count(f"edge K{k} T{t} matched storage checks") == 1,
                    "edge",
                    k,
                    t,
                )
    else:
        status = (
            "560 main, 15 strided with signals, 285 edge rows. All output and guard bytes matched. CPU scales and finite main codes verified."
            if kit == "audit"
            else "200 main, 15 strided with signals, 95 edge rows. All output and guard bytes matched."
        )
        check(log.rstrip().endswith(status), "check", p)
    groups = defaultdict(lambda: defaultdict(dict))
    l2 = {}
    with (p / "run.csv").open() as f:
        for x in csv.DictReader(f):
            if projection:
                key = x["op"], int(x["rows"]), int(x["k"]), int(x["tokens"])
                fact = (int(x["tile_rows"]), int(x["l2"]))
                check(
                    int(x["sms"]) == sms[gpu] and l2.setdefault(key, fact) == fact,
                    "hardware",
                    key,
                )
                check(x["schedule"] == replay(gpu, *key, *fact)[0], "schedule", x)
            else:
                key = tuple(
                    int(x[n])
                    for n in ["k", "tokens", "ldx", "pair", "order", "mins", "parts"]
                )
            arm = x["arm"]
            u = float(x["us"])
            turn = int(x["turn"])
            check(
                math.isfinite(u) and u > 0 and turn not in groups[key][arm],
                "bad trial",
                x,
            )
            groups[key][arm][turn] = u
    check(
        set(groups) == set(proj_shapes() if projection else quant_shapes(kit, gpu)),
        "matrix",
        p,
    )
    arms = spec[kit]
    for key in sorted(groups):
        trials = groups[key]
        check(set(trials) == set(arms), "arms", key)
        ids = range(run["turns"])
        check(all(set(v) == set(ids) for v in trials.values()), "turns", key)
        g = {a: [trials[a][i] for i in ids] for a in arms}
        if projection:
            op, m, k, t = key
            sample_count = 3 * (2 * (t // 32) + t % 32)
            check(
                log.count(f"oracle rows={m} K={k} T={t} samples={sample_count}\n") == 1,
                "oracle",
                key,
            )
            ld, pair, order, mins, parts = k, 1, 0, 8, ""
            plan, active = replay(gpu, *key, *l2[key])
        else:
            k, t, ld, pair, order, mins, parts = key
            op, m, plan = "quantize", 0, ""
            active = int(k == ld and (gpu, k, t, pair, order, mins, parts) in live)
        chosen = {"wing": "p128", "zoom": "sp256"}.get(kit, "packet")
        alt = arms[1]
        lower = [min(a, b) for a, b in zip(g["base"], g[alt])]
        yield [
            run["run"],
            gpu,
            kit,
            op,
            m,
            k,
            t,
            ld,
            pair,
            order,
            mins,
            parts,
            active,
            len(ids),
            chosen,
            alt,
            *[f"{med(v):.5f}" for v in [g["base"], g[alt], g[chosen]]],
            gain(g["base"], g[chosen]),
            gain(lower, g[chosen]),
            sum(a > b for a, b in zip(g["base"], g[chosen])),
            *(
                gain(g["base"], g[arm]) if arm in g else ""
                for arm in ("p64", "p128", "p256", "sp128", "sp256")
            ),
            plan,
        ]


if __name__ == "__main__":
    runs = verify_artifacts()
    live = profile()
    sys.stdout.reconfigure(newline="")
    emit = csv.writer(sys.stdout, lineterminator="\n")
    emit.writerow(
        "run gpu kit op rows k tokens ld pair order mins signals modeled turns candidate alternate before_us alternate_us after_us gain_pct gain_min_pct wins p64_pct p128_pct p256_pct sp128_pct sp256_pct schedule".split()
    )
    for run in runs:
        emit.writerows(audit(run, live))
