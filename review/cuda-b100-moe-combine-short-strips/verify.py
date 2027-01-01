"""Check packet digests, exactness logs and mirrored events. Emit paired CSV."""

from pathlib import Path
import csv, json, hashlib, tarfile, sys, math
from collections import Counter, defaultdict
from itertools import product
from statistics import median

root = Path(__file__).parent
controls = ("stock", "fixed8", "pairs", "early")
arms = {
    "test": controls + ("sync", "async4", "async16"),
    "join": controls + ("sync", "async4", "async16", "joined", "swapped", "scalar"),
    "warp": (
        "stock",
        "pairs",
        "early",
        "async4",
        "async16",
        "ffma",
        "rib4",
        "rib16",
        "before",
        "pack",
        "tiny",
        "wide",
    ),
    "proof": controls + ("joined",),
    "limit": controls + ("joined",),
}


def digest(b):
    return hashlib.sha256(b).hexdigest()


def need(x, reason):
    if not x:
        raise ValueError(str(reason))


def validate():
    hashes = root / "SHA256SUMS"
    if hashes.exists():
        for line in hashes.read_text().splitlines():
            sha, rel = line.split("  ", 1)
            need(digest((root / rel).read_bytes()) == sha, rel)
    for name in arms:
        with tarfile.open(root / "kits" / (name + ".tgz")) as f:
            files = {x.name: f.extractfile(x).read() for x in f if x.isfile()}
            entries = dict(
                (rel, sha)
                for sha, rel in (
                    line.split("  ", 1)
                    for line in files.pop("files.sha256").decode().splitlines()
                )
            )
            need(entries == {key: digest(b) for key, b in files.items()}, name)
    counts = Counter()
    for q in csv.DictReader((root / "windows.csv").open()):
        need(
            q["same_text"] == "1"
            and q["actual_sha256"] == q["reference_sha256"]
            and q["actual_size"] == q["reference_size"],
            q,
        )
        counts[q["arch"], q["comparison"]] += 1
    need(
        counts
        == {
            (arch, kind): n
            for arch in ("75", "86", "89", "120a", "120f", "121a")
            for kind, n in [("fallback", 28), ("stock", 12), ("candidate", 8)]
        },
        counts,
    )


def cases(kit):
    if kit in ("proof", "limit"):
        timed = list(product(range(2, 5), (768, 2560, 4096), range(9, 17), range(4)))
        if kit == "proof":
            timed += list(product(range(2, 5), (64, 8192, 16384), range(9, 17), (1,)))
        else:
            timed += [
                (t, h, k, m)
                for t, k, m in product(range(2, 5), range(9, 17), range(4))
                for h in ((32768 // k // 64) * 64, (32768 // k // 64 + 1) * 64)
                if h != 2560
            ]
        check = list(
            product(range(1, 6), (520, 576), range(8, 18), (0, -1, -2, 1, 2, 3, 5, 7))
        )
    elif kit == "join":
        timed = list(
            product(range(2, 5), (768, 1536, 2560, 4096, 8192), (10,), range(4))
        )
        check = list(product(range(2, 5), (832,), (10,), (0, -1, 1, 2, 3)))
    else:
        timed = [
            (t, h, 10, m)
            for t in (2, 3, 4, 6, 8, 12, 16)
            for h, m in [(768, 0), (2560, 1), (2560, 3), (4096, 0), (4096, 3)]
        ]
        check = list(product((2, 3, 7, 16), (832,), (10,), (0, -1, 1, 2, 3)))
    return timed, check


def one(kit, gpu, cycles, seed, nvcc):
    d = root / "samples" / kit / gpu
    a = arms[kit]
    timed, check = cases(kit)
    lines = (d / "test.log").read_text().splitlines()
    need(lines[-1] == "all fields equal", (kit, gpu, "failed"))
    need(("BUILD cuda134" in lines) == (nvcc == "13.4.59"), nvcc)
    expected = [
        f"T={t} H={h} K={k} mode={m} arms={len(a)} equal"
        for t, h, k, m in timed + check
    ]
    need(
        sorted(expected) == sorted(x for x in lines if x.startswith("T=")),
        (kit, gpu, "coverage"),
    )
    data = defaultdict(lambda: defaultdict(dict))
    for r in csv.DictReader((d / "run.csv").open()):
        key = tuple(int(r[c]) for c in ("t", "h", "k", "mode"))
        turn = int(r["turn"])
        row = data[key][turn]
        name = r["arm"]
        us = float(r["us"])
        need(
            int(r["depth"]) == 24
            and name in a
            and name not in row
            and us > 0
            and math.isfinite(us),
            r,
        )
        row[name] = us
    need(set(data) == set(timed), (kit, gpu, "wrong shapes"))
    ctl = tuple(k for k in controls if k in a)
    for key, d in sorted(data.items()):
        need(set(d) == set(range(2 * cycles)), (kit, gpu, key, "turns"))
        samples = []
        for j in range(0, 2 * cycles, 2):
            need(
                tuple(d[j]) == tuple(reversed(d[j + 1])) and set(d[j]) == set(a),
                (kit, gpu, key, "mirror"),
            )
            samples.append({k: (d[j][k] + d[j + 1][k]) / 2 for k in a})
        stock = [x["stock"] for x in samples]
        best = [min(x[k] for k in ctl) for x in samples]
        t, h, k, m = key
        selected = int(
            2 <= t <= 4 and 9 <= k <= 16 and h % 64 == 0 and 2 * h * k <= 65536
        )
        for arm in a:
            if arm == "stock":
                continue
            proposed = [x[arm] for x in samples]

            def gain(b):
                return 100 * (median(x / y for x, y in zip(b, proposed)) - 1)

            yield [
                kit,
                gpu,
                nvcc,
                seed,
                cycles,
                *key,
                selected,
                arm,
                *(
                    f"{x:.6f}"
                    for x in [
                        median(stock),
                        median(best),
                        median(proposed),
                        gain(stock),
                        gain(best),
                    ]
                ),
                sum(x / y >= 1.05 for x, y in zip(best, proposed)),
            ]


if __name__ == "__main__":
    validate()
    runs = json.loads((root / "runs.json").read_text())
    need(len(runs) == len(set(tuple(x[:2]) for x in runs)), "duplicate run")
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(
        "kit gpu nvcc seed cycles t h k mode eligible arm stock_us best_us arm_us stock_gain_pct best_gain_pct wins_over_best".split()
    )
    for run in runs:
        w.writerows(one(*run))
