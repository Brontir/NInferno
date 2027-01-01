"""Verify every sample, launch configuration and inclusion before emitting paired cells."""

from pathlib import Path
from statistics import median
from collections import defaultdict
import csv
import hashlib
import json
import math
import re
import sys
import tarfile

root = Path(__file__).parent
arms = {
    "fleet": ("stock", "stores", "paired", "swizzle"),
    "fleetproj": ("stock", "stores", "paired", "swizzle"),
    "screen": ("stock", "once", "groups", "run", "swizzle"),
    "chain": ("stock", "groups", "swizzle"),
    "proof": ("stock", "stores", "run", "swizzle"),
    "full": ("stock", "stores", "run", "swizzle"),
}
l2_mb = {
    "RTX_3070": 4,
    "RTX_3060_Ti": 4,
    "RTX_4060_Ti": 32,
    "RTX_5070": 48,
    "RTX_3090": 6,
    "RTX_3080": 5,
    "RTX_4070_Ti": 48,
    "RTX_4070": 36,
    "RTX_4090": 72,
    "RTX_5080": 64,
    "RTX_5090": 96,
    "RTX_5070_Ti": 48,
    "RTX_4080S": 64,
}
orders = ("Halves", "Quarters", "Eighths", "Nibbles", "Pairs", "Straight")


def check(ok, *msg):
    if not ok:
        raise ValueError(msg)


def hashes():
    f = root / "SHA256SUMS"
    if f.exists():
        for line in f.read_text().splitlines():
            sha, name = line.split("  ", 1)
            check(hashlib.sha256((root / name).read_bytes()).hexdigest() == sha, name)


def provenance():
    # The full projection and standalone harness must use the same headers.
    headers = {}
    for kit in ("screen", "chain", "proof", "full", "fleet", "fleetproj"):
        with tarfile.open(root / "kits" / (kit + ".tgz")) as a:
            headers[kit] = a.extractfile("inc/ops/generic/generic_wide.cuh").read()
            probe = a.extractfile("probe.cuh").read()
            if kit not in ("screen", "chain"):
                original = headers["screen"]
                i = original.index(
                    b"template <WideOrder Order>\n__global__ void __launch_bounds__(kPrepareThreads)"
                )
                j = original.index(b"// Sixteen rows by eight tokens", i)
                kernel = original[i:j].replace(
                    b"wide_prepare_kernel", b"stock_prepare_kernel"
                )
                check(kernel in probe, "original control", kit)
    for a, b in (("screen", "chain"), ("proof", "full"), ("fleet", "fleetproj")):
        check(headers[a] == headers[b], "header mismatch", a, b)
    with (root / "windows.csv").open() as f:
        words = list(csv.DictReader(f))
    check(
        len(words) == 36
        and {(x["arch"], x["source"], x["order"]) for x in words}
        == {
            (arch, source, str(i))
            for arch in ("86", "89", "120a")
            for source in ("stock", "changed")
            for i in range(6)
        },
        "text coverage",
    )
    for x in words:
        check(
            x["actual_bytes"] == x["kit_bytes"]
            and x["actual_sha256"] == x["kit_sha256"]
            and x["same_text"] == "1",
            "text mismatch",
            x,
        )


def bundle(kit):
    with tarfile.open(root / "kits" / (kit + ".tgz")) as archive:
        src = {f.name: archive.extractfile(f).read() for f in archive if f.isfile()}
    sha = src.pop("files.sha256").decode().splitlines()
    check(len(sha) == len(src), kit, "file count")
    for line in sha:
        digest, name = line.split("  ", 1)
        check(hashlib.sha256(src[name]).hexdigest() == digest, kit, name)
    facts = {}
    for line in src["boards.inc"].decode().splitlines():
        if line.startswith("{"):
            name, arch, sms, rate, _ = json.loads("[" + line[1 : line.index("}")] + "]")
            facts[name.removeprefix("NVIDIA GeForce ").replace(" ", "_")] = (
                arch,
                sms,
                int(rate * sms),
            )
    facts["RTX_4080S"] = facts["RTX_4080_SUPER"]
    shapes, edges = [], []
    if kit in ("screen", "proof", "fleet"):
        for order in range(6):
            for m, k, t, edge in re.findall(
                r"run\((\d+), (\d+), (\d+)(, true)?\);", src["main.cu"].decode()
            ):
                (edges if edge else shapes).append((str(order), int(m), int(k), int(t)))
        check(
            (len(shapes), len(edges)) == ((114, 90) if kit != "screen" else (84, 36)),
            kit,
            "coverage",
        )
        return facts, shapes, edges, {}
    raw = src["manifest.json"]
    check(
        hashlib.sha256(raw).hexdigest() in src["fetch_public.py"].decode(),
        kit,
        "weight manifest",
    )
    files = json.loads(raw)
    sizes = {}
    for item in files:
        check(
            item["revision"] in item["url"] and len(item["revision"]) == 40,
            kit,
            "pinned",
        )
        name = item["file"].removesuffix(".bin")
        sizes[name] = item["bytes"]
        k, m = item["parts"][0]["dims"]
        for p in item["parts"]:
            check(
                p["dims"] == [k, m]
                and p["bytes"] == k // 256 * m * {12: 144, 13: 176}[p["type"]],
                kit,
                name,
                "dims",
            )
        for t in (72, 128, 337, 1024):
            shapes.append((name, m, k, t))
    check(len(shapes) == 36 and len(sizes) == 9, kit, "weights")
    return facts, shapes, edges, sizes


def ceil(a, b):
    return (a + b - 1) // b


def plan(arch, sms, dram, l2, shape):
    name, m, k, t = shape
    if name == "gate4096":
        m = 16 * ceil(m, 8)
    rows = ceil(m, 256)
    n = k // 256
    part = ceil(n, 16)
    parts = ceil(n, part)
    candidates = []
    for c, price in [(96, 13600), (64, 9680), (32, 6470)]:
        units = rows * ceil(t, c)
        start = 3580 + 195 * c
        unit = start + n * price
        candidates.append((ceil(units, sms) * unit, c, 0, units, 0))
        left = units % sms
        if not left:
            continue
        whole = units - left
        step = (c // 8 + 1) * 16 * 256
        for own in range(parts - 1, -1, -1):
            handed = left * (parts - own)
            helpers = min(sms - left if own else sms, handed)
            helper = ceil(handed, helpers) * (part * price + 2350)
            spill = max(0, handed * step - l2 // 4)
            clocks = whole // sms * unit + start + spill * 11 // (10 * dram)
            if own:
                clocks += max(own * part * price, helper) + (parts - own) * (
                    780 + 26 * c
                )
            else:
                clocks += helper + parts * step // 8 * min(8, ceil(left * 8, sms)) // 12
            candidates.append(
                (
                    clocks,
                    c,
                    handed * 8 if own else 0,
                    whole + helpers + (left if own else 0),
                    0 if own else left * 8,
                )
            )
    _, c, flags, grid, collectors = min(candidates, key=lambda x: x[0])
    nt = ceil(t, c) * c
    under = arch >= 90 and (t // 16 * 8 + min(8, t % 16)) <= sms and grid <= sms
    ahead = arch == 89 and nt // c <= 2 and rows * n >= 4 * sms
    return c, nt, flags, grid, collectors, int(under), int(ahead)


def verify(config, info):
    label, kit, gpu, turns, seed = config
    folder = root / "samples" / label / gpu
    log = (folder / "test.log").read_text()
    facts, shapes, edges, sizes = info
    arch, sms, dram = facts[gpu]
    l2 = l2_mb[gpu] << 20
    if sizes:
        check(
            "whole projection and activation planes equal" in log, config, "projection"
        )
    else:
        check(
            "all values, scales, flags, padding, guards and input identical" in log,
            config,
            "activation",
        )
    expected = {}
    for s in shapes + edges:
        op, m, k, t = s
        c, nt, flags, grid, collectors, under, ahead = plan(arch, sms, dram, l2, s)
        if sizes:
            text = f"op={op} k={k} t={t} n={nt} flags={flags} output={2 * m * t} bytes equal"
        else:
            edge = s in edges
            if edge:
                flags = nt // 2 * 256 + 3
            mode = "bytes" if edge else "host"
            text = f"order={op} k={k} t={t} n={nt} flags={flags} oracle={mode} ok"
        check(log.count(text) == 1, config, s, text)
        if s in edges:
            continue
        expected[s] = dict(sms=sms, cols=c, flags=flags, ctas=nt // 2, under=under)
        if sizes:
            expected[s].update(
                l2=l2,
                grid=grid,
                ahead=ahead,
                collectors=collectors,
                copies=ceil(2 * l2, sizes[op]) + 1,
            )
    raw = defaultdict(dict)
    with (folder / "run.csv").open() as f:
        for x in csv.DictReader(f):
            shape = (x["order"], int(x["rows"]), int(x["k"]), int(x["t"]))
            for name, val in expected[shape].items():
                check(int(x[name]) == val, shape, gpu, name, x[name], val)
            key = x["arm"], int(x["turn"])
            us = float(x["us"])
            check(
                math.isfinite(us) and us > 0 and key not in raw[shape],
                config,
                shape,
                key,
            )
            raw[shape][key] = us
    check(set(raw) == set(shapes), config, "complete")
    for s in shapes:
        vs = raw[s]
        check(
            set(vs) == {(a, i) for a in arms[kit] for i in range(turns)},
            s,
            "complete arms",
        )
        base = [vs["stock", i] for i in range(turns)]
        op, m, k, t = s
        if not sizes:
            op = orders[int(op)]
        for arm in arms[kit][1:]:
            alt = [vs[arm, i] for i in range(turns)]
            gain = 100 * (median(a / b for a, b in zip(base, alt)) - 1)
            yield (
                label,
                kit,
                seed,
                gpu,
                turns,
                op,
                m,
                k,
                t,
                expected[s]["cols"],
                expected[s]["under"],
                arm,
                f"{median(base):.6f}",
                f"{median(alt):.6f}",
                f"{gain:.5f}",
                sum(a > b for a, b in zip(base, alt)),
            )


if __name__ == "__main__":
    hashes()
    provenance()
    runs = json.loads((root / "runs.json").read_text())
    info = {k: bundle(k) for k in sorted({r[1] for r in runs})}
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(
        "run,kit,seed,gpu,turns,op,rows,k,t,columns,under,arm,stock_us,arm_us,paired_gain_pct,wins".split(
            ","
        )
    )
    for run in runs:
        w.writerows(verify(run, info[run[1]]))
