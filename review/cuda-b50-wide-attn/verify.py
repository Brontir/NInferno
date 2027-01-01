"""Verify stage manifests, complete paired rounds and exact-output logs. Print LF CSV."""

import csv
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median
import sys
import tarfile

root = Path(__file__).parent
arms = {
    "tiles": ("stock", "reg", "owned", "cached"),
    "span": ("stock", "lane", "warp"),
    "safe": (),
    "trunk": ("stock", "hybrid", "visible", "scale", "together"),
    "fused": ("stock", "hybrid", "visible", "scale", "together"),
    "proof": ("stock", "packed", "mask", "both"),
}
columns = "one d g wr bc sum16 t prior window mode".split()
pattern = r"^(?:one=(\d+) )?D=(\d+) G=(\d+) WR=(\d+) Bc=(\d+) sum16=(\d+) T=(\d+) prior=(\d+) window=(\d+) mode=(\d+) bytes=(\d+) equal$"


def check(valid, *note):
    if not valid:
        raise ValueError(note)


def provenance():
    if (root / "SHA256SUMS").exists():
        for line in (root / "SHA256SUMS").read_text().splitlines():
            sha, name = line.split("  ", 1)
            check(hashlib.sha256((root / name).read_bytes()).hexdigest() == sha, name)
    for kit in arms:
        with tarfile.open(root / "kits" / (kit + ".tgz")) as f:
            names = f.getnames()
            for item in names:
                check(not item.startswith("/") and ".." not in item, item)
            files = f.extractfile("files.sha256").read().decode().splitlines()
            check(len(names) == len(files) + 1, kit)
            for item in files:
                sha, name = item.split("  ", 1)
                check(
                    hashlib.sha256(f.extractfile(name).read()).hexdigest() == sha,
                    kit,
                    name,
                )
            if kit == "proof":
                src = (
                    f.extractfile("inc/ops/softmax_attention/gemma4/kernel.cuh")
                    .read()
                    .decode()
                )
                bench = f.extractfile("bench.cuh").read().decode()
                old = src[
                    src.index("#if defined(NINFERNO_GEMMA4_THIN_DECODE)") : src.index(
                        "// The partials of one output row"
                    )
                ]
                old = old.replace(
                    "void gemma4_attention_fp16_kernel(", "void stock_kernel("
                )
                check(
                    "".join(old.split()) in "".join(bench.split()),
                    "renamed stock differs",
                )
    for suffix in ("windows.csv", "windows128.csv"):
        words = list(csv.DictReader((root / suffix).open()))
        check(len(words) == (71 if suffix == "windows.csv" else 28), suffix, len(words))
        for r in words:
            check(r["actual_bytes"] == r["kit_bytes"] and int(r["page_pairs"]) >= 0, r)
            check((r["actual_sha256"] == r["kit_sha256"]) == (r["same_text"] == "1"), r)
            check((r["same_text"] == "1") == (int(r["page_pairs"]) == 0), r)
            if r["kernel"] == "both":
                check(r["same_text"] == "1", r)


def rows(run):
    kit, label, gpu, rounds, seed, count, rejected = run
    folder = root / "samples" / label / gpu
    log = (folder / "test.log").read_text()
    check(("FAIL:" in log) == bool(rejected), label, gpu)
    check(("all prefill bytes equal" in log) != bool(rejected), label, gpu)
    if kit == "proof":
        check("65536 paired words x 19 scales equal" in log, label, gpu)
        if gpu.startswith("RTX_5"):
            check("V13.4.59" in log, label, gpu)
    if kit in ("trunk", "safe", "fused"):
        check("65536 paired words x 18 scales equal" in log, kit, gpu)
    matched = {}
    for m in re.finditer(pattern, log, re.MULTILINE):
        key = tuple(int(x or 1) for x in m.groups()[:-1])
        check(key not in matched, kit, gpu, key)
        matched[key] = int(m.groups()[-1])
    raw = list(csv.DictReader((folder / "run.csv").open()))
    check(len(raw) == count, kit, gpu, len(raw), count)
    grouped = defaultdict(lambda: defaultdict(dict))
    regs = {}
    for v in raw:
        k = tuple(int(v.get(n, 1)) for n in columns)
        a = v["arm"]
        j = int(v["turn"])
        us = float(v["us"])
        check(
            k in matched and j not in grouped[k][a] and math.isfinite(us) and us > 0,
            k,
            j,
        )
        grouped[k][a][j] = us
        r = (v["regs"], v["local"], v["shared"])
        check(regs.setdefault((k, a), r) == r, k, a)
    check(set(grouped) == {k for k in matched if k[6] > 71}, kit, gpu)
    if kit == "proof":
        n = 4 + int(not gpu.startswith("RTX_3")) + int(gpu.startswith("RTX_5"))
        check(
            len(matched) == 10 * n and len(grouped) == 7 * n, label, gpu, len(matched)
        )
        for k, b in matched.items():
            check(b == 2 * k[1] * k[6] * k[2] * (2 if k[2] == 16 else 8), k, b)
    for k, data in sorted(grouped.items()):
        check(set(data) == set(arms[kit]), k, data.keys())
        for a, v in data.items():
            check(set(v) == set(range(rounds)), k, a, v.keys())
        stock = data["stock"]
        for a in arms[kit][1:]:
            m = data[a]
            gains = [100 * (stock[j] / m[j] - 1) for j in range(rounds)]
            admitted = kit == "proof" and a == "both" and k[3:5] == (8, 64)
            yield [
                kit,
                label,
                gpu,
                rounds,
                seed,
                rejected,
                int(admitted),
                *k,
                a,
                matched[k],
                *regs[k, "stock"][:2],
                *regs[k, a],
                f"{median(stock.values()):.6f}",
                f"{median(m.values()):.6f}",
                f"{median(gains):.5f}",
                sum(x > 0 for x in gains),
            ]


if __name__ == "__main__":
    provenance()
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(
        [
            "kit",
            "sample",
            "gpu",
            "rounds",
            "seed",
            "rejected",
            "primary",
            *columns,
            "arm",
            "output_bytes",
            "regs0",
            "local0",
            "regs",
            "local",
            "shared",
            "stock_us",
            "arm_us",
            "gain_pct",
            "wins",
        ]
    )
    for run in json.loads((root / "runs.json").read_text()):
        w.writerows(rows(run))
