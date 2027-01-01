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


def cases(kit):
    if kit in ["rank", "pilot"]:
        return [
            (t, 512, k, m, 0, 16)
            for k in (8, 10, 12)
            for t in (1, 2, 3, 4, 5, 8)
            for m in (1, 2)
        ]
    return [
        (t, 512, 10, m, dep, 16) for m in (2, 35) for t in range(1, 9) for dep in (0, 1)
    ] + [(t, e, 8, 1, 0, 16) for e in (257, 384, 511, 512) for t in (1, 2, 4, 8)]


def validate():
    hashes = root / "SHA256SUMS"
    if hashes.exists():
        for line in hashes.read_text().splitlines():
            sha, rel = line.split("  ", 1)
            need(digest((root / rel).read_bytes()) == sha, rel)
    for kit in ["pilot", "rank", "mixed", "proof", "adapt", "nostep"]:
        with tarfile.open(root / "kits" / (kit + ".tgz")) as f:
            body = {x.name: f.extractfile(x).read() for x in f if x.isfile()}
            for line in body["files.sha256"].decode().splitlines():
                sha, name = line.split("  ", 1)
                need(digest(body[name]) == sha, name)
            if kit == "pilot":
                stock = body["stock.cuh"]
            if kit in ("pilot", "rank", "mixed"):
                need(stock == body["stock.cuh"], kit)
            if kit == "adapt":
                before = body
            if kit == "nostep":
                hh = "inc/ops/moe/moe_route.cuh"
                need(
                    sorted(
                        k
                        for k in set(body) | set(before)
                        if body.get(k) != before.get(k)
                    )
                    == ["files.sha256", hh],
                    "unexpected source drift",
                )
                need(
                    body[hh]
                    == before[hh].replace(
                        b"    float m = NegInf;\n    if (!a.sigmoid) {",
                        b"    float m = NegInf;\n    if (!Prepared && !a.sigmoid) {",
                        1,
                    ),
                    "prepared peak branch",
                )
            if kit == "mixed":
                manifest = body["manifest.json"]
            if kit in ("mixed", "proof", "adapt", "nostep"):
                need(manifest == body["manifest.json"], kit)
                m = json.loads(body["manifest.json"])
                need(
                    digest(body["manifest.json"]).encode() in body["fetch_public.py"],
                    "weights manifest",
                )
                need(len(m["ranges"]) == 2, "two gate matrices")
                for t in m["ranges"]:
                    need(
                        t["type"] == 0
                        and t["dims"] == [2560, 512]
                        and math.prod(t["dims"]) * 4 == t["bytes"]
                        and 0 <= t["offset"] <= m["shard_bytes"] - t["bytes"],
                        t,
                    )
                    need(
                        (t["sha256"] + "  " + t["file"]).encode()
                        in body["weights.sha256"],
                        t,
                    )
    groups = defaultdict(set)
    for d in csv.DictReader((root / "windows.csv").open()):
        k = (d["arch"], d["comparison"])
        need(d["entry"] not in groups[k], d)
        groups[k].add(d["entry"])
        need(
            int(d["same_text"]) == 1 and d["actual_sha256"] == d["reference_sha256"], d
        )

    for arch in ["75", "86", "89", "120a", "121a", "120f"]:
        need(
            len(groups[arch, "fallback"]) == (31 if arch in ("75", "86", "89") else 39),
            arch,
        )
    for arch in ["120a", "121a", "120f"]:
        need(len(groups[arch, "stock"]) == 9, ("producer and selection controls", arch))
        need(len(groups[arch, "candidate"]) == 4, ("adaptive kernels", arch))


def parse(run):
    kit, gpu, cycles, seed, cuda = run
    pth = root / "samples" / kit / gpu
    log = (pth / "test.log").read_text()
    arms = {
        "pilot": ["stock", "known", "coop8", "coop16"],
        "rank": ["stock", "known", "q2", "q3", "q4"],
        "mixed": ["stock", "vary", "fixed", "q3", "q4", "fixedq3"],
        "proof": ["stock", "known", "adaptive", "candidate"],
        "adapt": ["stock", "known", "adaptive", "candidate"],
        "nostep": ["stock", "known", "adaptive", "candidate"],
    }[kit]
    need("all fields equal" in log and "FAIL:" not in log, pth)
    need(("BUILD cuda134" in log) == (cuda == "13.4.59"), cuda)
    expect = cases(kit)

    def require_log(t, e, k, m, dep=0):
        need(
            f"T={t} E={e} k={k} mode={m} dep={dep} arms={len(arms)} equal" in log,
            (t, e, k, m, dep),
        )

    for t in [1, 2, 3, 4, 5, 8]:
        for e in [257, 512] if kit in ("pilot", "rank") else [257, 263, 383, 511, 512]:
            for m in range(0, -7, -1):
                require_log(t, e, 10, m)
    if kit in ("mixed", "proof", "adapt", "nostep"):
        for k in [1, 2, 7, 9, 16, 32]:
            for t in [1, 4]:
                require_log(t, 512, k, 1)
    with (pth / "run.csv").open() as f:
        rows = iter(csv.DictReader(f))
        for case in expect:
            t, e, k, m, dep, depth = case
            require_log(t, e, k, m, dep)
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
                                for key in ("t", "e", "k", "mode", "dep", "depth")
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
                timings.append(sample)
            for arm in arms[1:]:
                ratios = [a["stock"] / a[arm] for a in timings]
                control = arms[-2] if kit in ("proof", "adapt", "nostep") else arms[1]
                yield [
                    kit,
                    gpu,
                    cuda,
                    cycles,
                    seed,
                    *case,
                    arm,
                    *(
                        f"{median(a[v] for a in timings):.6f}"
                        for v in ("stock", arm, control)
                    ),
                    f"{100 * (median(ratios) - 1):.4f}",
                    control,
                    f"{100 * (median(a[control] / a[arm] for a in timings) - 1):.4f}",
                    sum(x >= 1.05 for x in ratios),
                    sum(x > 1 for x in ratios),
                ]
        need(next(rows, None) == None, "trailing sample")


if __name__ == "__main__":
    validate()
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(
        "kit gpu cuda cycles seed t e k mode chain depth arm stock_us candidate_us control_us gain_pct control vs_control_pct cycles_ge5 cycles_positive".split()
    )
    seen = set()
    for run in json.loads((root / "runs.json").read_text()):
        key = tuple(run[:2])
        need(key not in seen, key)
        seen.add(key)
        out.writerows(parse(run))
