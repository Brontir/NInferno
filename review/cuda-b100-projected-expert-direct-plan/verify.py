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


def cases(test, pdl):
    result = []
    for layer in [4] if test else [12, 37]:
        for t in [1, 2, 4, 8, 9, 12] if test else range(1, 13):
            result.append((t, 512, 10, layer, 0, 16))
    for e in [257, 384, 511, 512]:
        for t in [2, 16] if test else [2, 5, 16]:
            result.append((t, e, 8, 4 if test else 37, 0, 16))
    if pdl:
        for t in [1, 4, 8, 12] if test else [1, 4, 5, 8, 12]:
            result.append((t, 512, 10, 4 if test else 12, 1, 16))
    return result


def validate():
    hashes = root / "SHA256SUMS"
    if hashes.exists():
        for line in hashes.read_text().splitlines():
            sha, rel = line.split("  ", 1)
            need(digest((root / rel).read_bytes()) == sha, rel)
    for kit in ["test", "proof", "safe"]:
        with tarfile.open(root / "kits" / (kit + ".tgz")) as f:
            body = {x.name: f.extractfile(x).read() for x in f if x.isfile()}
            for line in body["files.sha256"].decode().splitlines():
                sha, name = line.split("  ", 1)
                need(digest(body[name]) == sha, name)
            if kit == "test":
                stock = body["stock.cuh"]
            else:
                need(stock == body["stock.cuh"], "stock drift")
                if kit == "proof":
                    measured = body
                if kit == "safe":
                    need(
                        sorted(
                            k
                            for k in set(measured) | set(body)
                            if measured.get(k) != body.get(k)
                        )
                        == ["candidate.cuh", "files.sha256", "oracle.cuh"],
                        "changes outside projection helper",
                    )

                    def compact(d):
                        code = d["oracle.cuh"].split(b"void reference", 1)[1]
                        return b"".join(code.split())

                    need(compact(measured) == compact(body), "reference changed")
                m = json.loads(body["manifest.json"])
                need(
                    digest(body["manifest.json"]).encode() in body["fetch_public.py"],
                    "weights manifest",
                )
                need(len(m["ranges"]) == 3, "three bias vectors")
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
    groups = defaultdict(set)
    for d in csv.DictReader((root / "windows.csv").open()):
        k = (d["arch"], d["comparison"])
        need(d["entry"] not in groups[k], d)
        groups[k].add(d["entry"])
        need(
            int(d["same_text"]) == 1 and d["actual_sha256"] == d["reference_sha256"], d
        )

    for arch in ["75", "86", "89", "120a"]:
        for label in ["candidate", "stock"]:
            need(len(groups[arch, label]) == 3, (arch, label))
        need(
            len(groups[arch, "fallback"]) == (94 if arch in ("86", "89") else 78), arch
        )


def parse(run):
    kit, gpu, cycles, seed, cuda = run
    pth = root / "samples" / kit / gpu
    log = (pth / "test.log").read_text()
    test = kit == "test"
    arms = ["stock", "ready", "direct"] + (
        ["stage", "scores", "scores512"] if test else ["candidate"]
    )
    need("all fields equal" in log and "FAIL:" not in log, pth)
    need(("BUILD cuda134" in log) == (cuda == "13.4.59"), cuda)
    expect = cases(test, cuda == "13.4.59")

    def require_log(t, e, k, m, dep=0):
        need(
            f"T={t} E={e} k={k} mode={m} dep={dep} arms={len(arms)} equal" in log,
            (t, e, k, m, dep),
        )

    for e in [257, 263, 383, 511, 512]:
        for m in range(0, -7, -1):
            require_log(3, e, 10, m)
    if not test:
        for t in [1, 4, 5, 8, 9, 12, 16]:
            for e in [257, 512]:
                for m in range(0, -7, -1):
                    require_log(t, e, 8, m)
        for k in [1, 2, 7, 9, 16, 32]:
            for t in [1, 4]:
                require_log(t, 512, k, 12)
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
            for arm in arms[2:]:
                r = [a["stock"] / a[arm] for a in timings]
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
                        for k in ("stock", "ready", "direct", arm)
                    ],
                    f"{100 * (median(r) - 1):.4f}",
                    f"{100 * (median(a['ready'] / a[arm] for a in timings) - 1):.4f}",
                    f"{100 * (median(a['direct'] / a[arm] for a in timings) - 1):.4f}",
                    sum(x >= 1.05 for x in r),
                    sum(x > 1 for x in r),
                ]
        need(next(rows, None) == None, "trailing sample")


if __name__ == "__main__":
    validate()
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(
        "kit gpu cuda cycles seed t e k layer dep depth arm stock_us ready_us direct_us candidate_us gain_pct vs_ready_pct vs_direct_pct cycles_ge5 cycles_positive".split()
    )
    seen = set()
    for run in json.loads((root / "runs.json").read_text()):
        key = tuple(run[:2])
        need(key not in seen, key)
        seen.add(key)
        out.writerows(parse(run))
