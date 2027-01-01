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
    "cuts": ("stock", "half", "thin", "coarse", "group"),
    "proof": ("stock", "split", "kept", "thin"),
    "guard": ("stock", "split", "kept", "thin"),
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
    with tarfile.open(root / "kits/cuts.tgz") as a:
        old = a.extractfile("inc/ops/generic/generic_wide.cuh").read()
    first = old.index(
        b"template <int Columns, class Args>\n__global__ void wide_collect_kernel"
    )
    end = old.index(b"} // namespace ninferno::ops::detail::generic::wide", first)
    stock = old[first:end].replace(b"wide_collect_kernel", b"stock_collect_kernel")
    for kit in ("proof", "guard"):
        with tarfile.open(root / "kits" / (kit + ".tgz")) as a:
            check(stock.strip() in a.extractfile("probe.cuh").read(), kit, "stock")
            probe = a.extractfile("inc/ops/generic/generic_wide.cuh").read()
            cut = b"// A lane's sums of a handed part"
            check(
                old[: old.index(cut)] == probe[: probe.index(cut)],
                kit,
                "producer setup",
            )
    words = list(csv.DictReader((root / "windows.csv").open()))
    check(
        len(words) == 90
        and {
            (x["arch"], x["reference"], x["kernel"], x["cols"], x["gate"])
            for x in words
        }
        == {
            (arch, kit, arm, c, gated)
            for arch in ("86", "89", "120a")
            for kit in ("proof", "guard")
            for arm in (
                ("split", "stock", "guard") if kit == "guard" else ("split", "stock")
            )
            for c in ("32", "64", "96")
            for gated in ("0", "1")
        },
        "text coverage",
    )
    for x in words:
        check(
            x["actual_bytes"] == x["kit_bytes"]
            and x["actual_sha256"] == x["kit_sha256"]
            and x["same_text"] == "1",
            "text",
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
    if kit == "cuts":
        with tarfile.open(root / "kits/proof.tgz") as a:
            raw = a.extractfile("manifest.json").read()
    else:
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
        for t in (
            65,
            72,
            80,
            96,
            112,
            128,
            144,
            192,
            209,
            256,
            337,
            384,
            512,
            768,
            1024,
        ):
            shapes.append((name, m, k, t))
    check(len(shapes) == 135 and len(sizes) == 9, kit, "weights")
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
    full = kit != "cuts"
    check(
        "FAIL:" not in log
        and log.strip().endswith(
            "whole projection and activation planes equal"
            if full
            else "all split rows and output bytes equal"
        ),
        config,
        "oracle",
    )
    for c in (32, 64, 96):
        for t in (1, 15, 17, 49, 93):
            for op, m, k in [
                ("edge", 521, 1280),
                ("edge_add", 521, 4096),
                ("edge_relu", 521, 4096),
                ("edge_gate", 265, 2816),
                ("edge_gelu", 265, 17408),
            ]:
                text = f"{op} m={m} k={k} t={t} cols={c} active="
                check(
                    len(
                        [
                            s
                            for s in log.splitlines()
                            if s.startswith(text)
                            and s.endswith(" equal")
                            and int(s.split("active=")[1].split()[0]) > 0
                        ]
                    )
                    == 1,
                    config,
                    text,
                )
    expected = {}
    for s in shapes:
        op, m, k, t = s
        c, nt, flags, grid, count, under, ahead = plan(arch, sms, dram, l2, s)
        if not count:
            continue
        text = (
            f"op={op} k={k} t={t} n={nt} flags={flags} output={2 * m * t} bytes equal"
            if full
            else f"{op} m={m} k={k} t={t} cols={c} active={count} equal"
        )
        check(log.count(text) == 1, config, s, text)
        parts = ceil(k // 256, ceil(k // 256, 16))
        common = dict(
            sms=sms,
            cols=c,
            parts=parts,
            under=under,
            l2=l2,
            grid=grid,
            bytes=count // 8 * parts * (c // 8 + 1) * 16 * 256,
        )
        if full:
            common.update(
                flags=flags,
                ctas=nt // 2,
                ahead=ahead,
                collectors=count,
                copies=ceil(2 * l2, sizes[op]) + 1,
            )
            phases = ["collector", "projection"]
            if t == 1024:
                check(
                    log.count(f"op={op} 4K and 8K equal") == 1, config, s, "long sweep"
                )
                phases += ["4096", "8192"]
            for phase in phases:
                expected[(phase + "_" + op, m, k, t)] = common
        else:
            common.update(ctas=count)
            expected[s] = common
    raw = defaultdict(dict)
    plan_info = {}
    with (folder / "run.csv").open() as f:
        for x in csv.DictReader(f):
            shape = (x["order"], int(x["rows"]), int(x["k"]), int(x["t"]))
            for name, val in expected[shape].items():
                check(int(x[name]) == val, shape, gpu, name, x[name], val)
            arm = x["arm"]
            count = int(x["collectors"] if full else x["ctas"])
            cols = int(x["cols"])
            groups = max(2, cols // 32)
            admitted = count * groups <= 8 * sms
            factor = {"stock": 1, "half": 2, "thin": cols // 16}.get(arm, groups)
            if arm == "split" and kit == "guard" and not admitted:
                factor = 1
            if arm == "split" and kit == "proof":
                check(admitted, shape, gpu, "guard")
            warps = min(
                8, ceil(count * (factor if arm in ("split", "group") else 1), sms)
            )
            ctas = ceil(count * factor, warps)
            check(
                int(x["warps"]) == warps and int(x["split"]) == factor,
                shape,
                arm,
                "warp assignment",
            )
            if arm == "split":
                check(ctas <= sms, shape, gpu, "one wave")
            plan_info[shape, arm] = (count, factor, warps, ctas)
            key = x["arm"], int(x["turn"])
            us = float(x["us"])
            check(
                math.isfinite(us) and us > 0 and key not in raw[shape],
                config,
                shape,
                key,
            )
            raw[shape][key] = us
    check(set(raw) == set(expected), config, "complete")
    for s in sorted(expected):
        vs = raw[s]
        check(
            set(vs) == {(a, i) for a in arms[kit] for i in range(turns)},
            s,
            "complete arms",
        )
        base = [vs["stock", i] for i in range(turns)]
        op, m, k, t = s
        phase, op = op.split("_", 1) if full else ("cuts", op)
        for arm in arms[kit][1:]:
            alt = [vs[arm, i] for i in range(turns)]
            gain = 100 * (median(a / b for a, b in zip(base, alt)) - 1)
            yield (
                label,
                kit,
                seed,
                gpu,
                turns,
                phase,
                op,
                m,
                k,
                t,
                expected[s]["cols"],
                expected[s]["under"],
                arm,
                *plan_info[s, arm],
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
        "run,kit,seed,gpu,turns,phase,op,rows,k,t,columns,under,arm,count,groups,warps,ctas,stock_us,arm_us,paired_gain_pct,wins".split(
            ","
        )
    )
    for run in runs:
        w.writerows(verify(run, info[run[1]]))
