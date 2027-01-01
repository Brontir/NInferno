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
labels = ("before", "joined", "mask")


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
    widths = (
        (
            49,
            52,
            53,
            56,
            57,
            60,
            61,
            62,
            63,
            64,
            81,
            88,
            89,
            92,
            93,
            95,
            96,
            125,
            127,
            128,
            255,
            256,
        )
        if kit == "mask"
        else (
            60,
            61,
            62,
            63,
            64,
            92,
            93,
            94,
            95,
            96,
            125,
            126,
            127,
            128,
            157,
            159,
            160,
            191,
            192,
            223,
            224,
            253,
            254,
            255,
            256,
            509,
            511,
            512,
        )
    )
    for k, m in [(4096, 12288), (5120, 17408)]:
        for t in widths:
            yield ("gate", m, k, t)
            yield ("store", 4096 if k == 4096 else 6144, k, t)
            yield ("add", k, m, t)


def schedule(arm, key, gpu, hardware, kit):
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
            last = 17 + (t - 17) % 32
            first_eligible = (17 if kit == "mask" else 29) if arm == "joined" else 32
            whole = (t - last) // 32 + (first_eligible <= last <= 32)
            most = min(whole, 8, max(1, l2 // size) if size else 8)
            best = math.inf
            for n in range(most, 1, -1):
                shares = min(cuts, sms // n)
                if not shares:
                    continue
                cost = ((steps * tiles + shares - 1) // shares + 6) / n
                if cost < best:
                    passes, ctas, best = n, shares * n, cost
        cols = ((2 * take + 7) // 8) * 8
        take = min(t, take * passes)
        groups.append(f"{take}x{ctas}c{cols}")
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
    screen = run["kit"] == "mask"
    for k in [4096, 5120] if screen else [4096, 5120, 17408]:
        for t in (
            [49, 57, 61, 63, 95, 127, 255]
            if screen
            else [61, 62, 63, 93, 95, 125, 127, 253, 255, 511]
        ):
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
                schedule(arm, key, run["gpu"], hw, run["kit"])[0] == row["schedule"],
                "schedule",
                row,
            )
            groups[key][arm][turn] = us
    check(set(groups) == set(shapes(run["kit"])), "matrix", p)
    for key in sorted(groups):
        op, rows, k, t = key
        if not screen:
            count = 3 * (2 * (t // 32) + t % 32)
            check(
                log.count(f"oracle rows={rows} K={k} T={t} samples={count}\n") == 1,
                "oracle",
                key,
            )
        trials = groups[key]
        check(set(trials) == set(labels), "arms", key)
        ids = range(run["turns"])
        check(all(set(v) == set(ids) for v in trials.values()), "turns", key)
        data = [trials[k] for k in labels]
        plans = [schedule(a, key, run["gpu"], machine[key], run["kit"]) for a in labels]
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
            gain([min(base[i], alt[i]) for i in ids], new),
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
        "run gpu op rows k tokens sms l2 tile_rows turns before_us joined_us mask_us gain_pct mask_gain_pct joined_over_mask_pct joined_over_per_turn_min_pct wins changed before joined mask before_planes_B joined_planes_B".split()
    )
    for run in runs:
        emit.writerows(load(run))
