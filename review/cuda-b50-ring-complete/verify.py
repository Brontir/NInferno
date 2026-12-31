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
labels = ("before", "joined", "maximum")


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


def shapes(kit):
    if kit == "gdn":
        for op, rows, k in [
            ("qkvz", 16384, 5120),
            ("z", 6144, 5120),
            ("z", 4096, 4096),
        ]:
            for t in (63, 64, 95, 96, 128, 160, 192, 224, 256, 512, 1024, 2048):
                yield (op, rows, k, t)
        return
    pilot = kit == "pilot"
    for k, m in [(4096, 12288), (5120, 17408)]:
        for t in (63, 64, 95, 96, 128, 160, 192, 224, 256, 512):
            yield ("gate", m, k, t)
        for t in (64, 96, 128, 256) if pilot else (64, 96, 128, 256, 512):
            if pilot:
                yield ("store", m, k, t)
            else:
                yield ("store", 4096 if k == 4096 else 6144, k, t)
                yield ("add", k, m, t)


def schedule(arm, key, gpu, hardware):
    op, rows, k, t = key
    sms, l2, r = hardware
    direct = gpu.startswith("RTX_40") and k > 12288
    check(
        r == (128 if direct or gpu.startswith("RTX_30") else 64),
        "row tile",
        gpu,
        key,
        r,
    )
    size = 0 if direct else k // 256 * 64 * (256 + 2 + 4 * 8)
    tiles = (rows * (2 if op == "gate" else 1) + r - 1) // r
    steps = k // 256
    cuts = tiles * min(steps, 15)
    groups = []
    peak = 0
    while t:
        take = 32 if t > 48 else t
        passes = 1
        ctas = min(cuts, sms)
        if t > 48:
            # Old law always drops the last pass. Its width is 17..48.
            whole = (t - (17 + (t - 17) % 32)) // 32
            if arm != "before" and t % 32 == 0:
                whole += 1
            most = min(whole, 8, max(1, l2 // size) if size else 8)
            best = math.inf
            for n in range(most, 1, -1):
                shares = min(cuts, sms // n)
                if not shares:
                    continue
                cost = ((steps * tiles + shares - 1) // shares + 6) / n
                if cost < best:
                    passes, ctas, best = n, shares * n, cost
                if arm == "maximum":
                    break
        take *= passes
        groups.append(f"{take}x{ctas}")
        peak = max(peak, passes * size)
        t -= take
    return "+".join(groups), peak


def load(run):
    p = ROOT / "samples" / run["run"] / run["gpu"]
    log = (p / "test.log").read_text()
    check(
        log.rstrip().endswith(
            "all stages restored signals, canaries intact and outputs identical"
        ),
        "correctness",
        p,
    )
    for k in (4096, 5120):
        for t in (64, 96, 256):
            check(
                log.count(f"edge K{k} T{t} matched signals restored") == 1, "edge", k, t
            )
    groups = defaultdict(lambda: defaultdict(dict))
    machine = {}
    with open(p / "run.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row["op"], int(row["rows"]), int(row["k"]), int(row["tokens"]))
            arm = row["arm"]
            turn = int(row["turn"])
            us = float(row["us"])
            check(
                math.isfinite(us) and us > 0 and turn not in groups[key][arm],
                "bad trial",
                row,
            )
            hw = tuple(int(row[k]) for k in ("sms", "l2", "tile_rows"))
            check(machine.setdefault(key, hw) == hw, "hardware", key)
            check(
                schedule(arm, key, run["gpu"], hw)[0] == row["schedule"],
                "schedule",
                row,
            )
            groups[key][arm][turn] = us
    check(set(groups) == set(shapes(run["kit"])), "matrix", p)
    for key in sorted(groups):
        trials = groups[key]
        check(set(trials) == set(labels), "arms", key)
        ids = range(run["turns"])
        check(all(set(v) == set(ids) for v in trials.values()), "turns", key)
        data = [trials[k] for k in labels]
        plans = [schedule(a, key, run["gpu"], machine[key]) for a in labels]
        m = [f"{med(v.values()):.4f}" for v in data]

        def gain(a, b):
            return f"{100 * (med(a[i] / b[i] for i in ids) - 1):.3f}"

        base, new, alt = data
        yield [
            run["run"],
            run["gpu"],
            *key,
            *machine[key],
            len(ids),
            *m,
            gain(base, new),
            gain(base, alt),
            gain(alt, new),
            sum(new[i] < base[i] for i in ids),
            int(plans[0][0] != plans[1][0]),
            *(v[0] for v in plans),
            plans[0][1],
            plans[1][1],
        ]


if __name__ == "__main__":
    runs = verify_artifacts()
    sys.stdout.reconfigure(newline="")
    emit = csv.writer(sys.stdout, lineterminator="\n")
    emit.writerow(
        "run gpu op rows k tokens sms l2 tile_rows turns before_us joined_us maximum_us gain_pct maximum_gain_pct joined_over_maximum_pct wins changed before joined maximum before_planes_B joined_planes_B".split()
    )
    for run in runs:
        emit.writerows(load(run))
