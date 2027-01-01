"""Verify the checksums, exactness logs and mirrored event pairs. Emit CSV."""

import csv, sys, io, json, hashlib, tarfile, math
from pathlib import Path
from statistics import median
from itertools import product
from collections import defaultdict

root = Path(__file__).parent


def digest(b):
    return hashlib.sha256(b).hexdigest()


def need(x, reason):
    if not x:
        raise ValueError(str(reason))


def cases(test):
    result = []
    for t in (
        [1, 4, 16, 64, 256, 1024, 4096]
        if test
        else [1, 2, 4, 8, 17, 64, 256, 1024, 4096]
    ):
        for w in [1, 0] if t in ([1, 64, 4096] if test else [1, 8, 64, 4096]) else [1]:
            for p in (0, 1):
                result.append(
                    (
                        t,
                        3072,
                        w,
                        p,
                        32
                        if t <= 16
                        else 16
                        if t <= 64
                        else 8
                        if t <= 256
                        else 2
                        if t <= 1024
                        else 1,
                    )
                )
    return result


def validate():
    hashes = root / "SHA256SUMS"
    if hashes.exists():
        for line in hashes.read_text().splitlines():
            sha, rel = line.split("  ", 1)
            need(digest((root / rel).read_bytes()) == sha, rel)
    for kit in ["test", "proof"]:
        with tarfile.open(root / "kits" / (kit + ".tgz")) as f:
            body = {x.name: f.extractfile(x).read() for x in f if x.isfile()}
            for line in body["files.sha256"].decode().splitlines():
                sha, name = line.split("  ", 1)
                need(digest(body[name]) == sha, name)
            if kit == "test":
                stock = body["stock.cuh"]
            else:
                need(stock == body["stock.cuh"], "stock drift")
                m = json.loads(body["manifest.json"])
                need(
                    digest(body["manifest.json"]).encode() in body["fetch_public.py"],
                    "weights manifest",
                )
                need(len(m["ranges"]) == 10, "ten tensors")
                for t in m["ranges"]:
                    need(
                        t["type"] == 0
                        and math.prod(t["dims"]) * 4 == t["bytes"]
                        and 0 <= t["offset"] <= m["shard_bytes"] - t["bytes"],
                        t,
                    )
                    need(
                        (t["sha256"] + "  " + t["file"]).encode()
                        in body["weights.sha256"],
                        t,
                    )
    for d in csv.DictReader((root / "windows.csv").open()):
        need(
            int(d["same_text"]) == 1 and d["actual_sha256"] == d["reference_sha256"], d
        )


def parse(run):
    kit, gpu, cycles, seed, cuda = run
    pth = root / "samples" / kit / gpu
    log = (pth / "test.log").read_text()
    test = kit == "test"
    arms = ["stock", "generic", "gates"] + (["reduce", "both"] if test else [])
    need("all fields equal" in log and "FAIL:" not in log, pth)
    need(("BUILD cuda134" in log) == (cuda == "13.4.59"), cuda)
    expect = cases(test)
    for h in [2049, 2893] if test else [2049, 2050, 2591, 2893, 3071, 3072]:
        for w, p in product([1, 0], repeat=2):
            need(
                f"T=5 H={h} W={w} P={p} depth=32 arms={len(arms)} equal" in log,
                (h, w, p),
            )
    with (pth / "run.csv").open() as f:
        rows = iter(csv.DictReader(f))
        for case in expect:
            t, h, w, p, depth = case
            need(
                f"T={t} H={h} W={w} P={p} depth={depth} arms={len(arms)} equal" in log,
                case,
            )
            timings = []
            for cycle in range(cycles):
                sample = defaultdict(float)
                order = []
                for j in [cycle * 2, cycle * 2 + 1]:
                    leg = []
                    for _ in arms:
                        row = next(rows)
                        need(
                            tuple(
                                int(row[key])
                                for key in ("t", "h", "write", "pair", "depth")
                            )
                            == case
                            and int(row["turn"]) == j,
                            row,
                        )
                        v = float(row["us"])
                        need(math.isfinite(v) and v > 0, v)
                        arm = row["arm"]
                        leg.append(arm)
                        sample[arm] += 0.5 * v
                    need(sorted(leg) == sorted(arms), leg)
                    if j & 1:
                        need(leg == order[::-1], leg)
                    order = leg
                sample["best"] = min(sample["stock"], sample["generic"])
                timings.append(sample)
            for arm in arms[2:]:
                r = [a["best"] / a[arm] for a in timings]
                yield [
                    kit,
                    gpu,
                    cuda,
                    cycles,
                    seed,
                    *case,
                    arm,
                    *[
                        f"{median(a[k] for a in timings):.6f}"
                        for k in ("stock", "generic", "best", arm)
                    ],
                    f"{100 * (median(r) - 1):.4f}",
                    sum(x >= 1.05 for x in r),
                    sum(x > 1 for x in r),
                ]
        need(next(rows, None) == None, "trailing sample")


if __name__ == "__main__":
    validate()
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(
        "kit gpu cuda cycles seed t h write pair depth arm stock_us generic_us fastest_us candidate_us gain_pct cycles_ge5 cycles_positive".split()
    )
    seen = set()
    for run in json.loads((root / "runs.json").read_text()):
        key = tuple(run[:2])
        need(key not in seen, key)
        seen.add(key)
        out.writerows(parse(run))
