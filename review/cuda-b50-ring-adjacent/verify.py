"""Verify sample integrity and emit paired cell medians as LF CSV."""

import csv, hashlib, itertools, json, math, sys, tarfile
from collections import defaultdict
from pathlib import Path
from statistics import median, geometric_mean

ROOT = Path(__file__).resolve().parent
PLAN = json.loads((ROOT / "runs.json").read_text())
SHAPES = [("gate", 12288, 4096, i) for i in [2, 4, 8]] + [
    ("store", 4096, 4096, 8),
    ("store", 12288, 4096, 8),
    ("store", 4096, 12288, 8),
    ("gate", 15360, 3840, 8),
    ("store", 2048, 2048, 8),
    ("gate", 17408, 5120, 8),
]
ACTUAL = [
    ("gate", rows, k, n)
    for n in range(2, 9)
    for rows, k in [(17408, 5120), (12288, 4096)]
]
ARMS = {
    "screen": ["adjacent", "clear", "separate"],
    "digits": ["digits", "wait4"],
    "pair": ["two", "four", "all"],
    "proof": ["signals", "clear", "selected"],
}


def check(ok, *args):
    if not ok:
        raise ValueError(args)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def validate():
    hashes = ROOT / "SHA256SUMS"
    if hashes.exists():
        for l in hashes.read_text().splitlines():
            h, f = l.split("  ", 1)
            check(f and not Path(f).is_absolute() and ".." not in f, h, f)
            check(h == digest((ROOT / f).read_bytes()), f)
    for kit, sha in PLAN["kits"].items():
        p = ROOT / "kits" / (kit + ".tgz")
        check(sha == digest(p.read_bytes()), kit)
        with tarfile.open(p) as a:
            files = {}
            for m in a.getmembers():
                check(
                    m.isfile()
                    and m.name not in files
                    and not m.name.startswith("/")
                    and ".." not in m.name
                    and not m.name.endswith(".bin"),
                    kit,
                    m.name,
                )
                files[m.name] = a.extractfile(m).read()
        sums = files.pop("files.sha256").decode().splitlines()
        check(
            sorted(sums) == sorted(digest(v) + "  " + k for k, v in files.items()),
            kit,
            "files",
        )
        check(
            b"rdc=true" in files["run.sh"] and b"rdc=false" in files["run.sh"],
            kit,
            "RDC",
        )
        if kit in ("pair", "proof"):
            check(
                digest(files["manifest.json"]).encode() in files["fetch_public.py"],
                kit,
                "manifest",
            )
            for spec in json.loads(files["manifest.json"]):
                check(
                    spec["revision"] in spec["url"] and len(spec["parts"]) == 2,
                    kit,
                    "origin",
                )
                a, b = spec["parts"]
                check(
                    a["offset"] == spec["offset"]
                    and b["offset"] == a["offset"] + a["bytes"]
                    and a["bytes"] + b["bytes"] == spec["bytes"],
                    kit,
                    "offsets",
                )
                check(
                    a["type"] == b["type"] == 12
                    and a["dims"] == b["dims"]
                    and 144 * math.prod(a["dims"]) // 256 == a["bytes"] == b["bytes"],
                    kit,
                    "layout",
                )
    for arch, count in [("89", 53), ("120a", 46)]:
        rows = list(csv.DictReader((ROOT / ("words" + arch + ".csv")).open()))
        check(
            len(rows) == count + 1
            and sum(1 for r in rows if r["old"] and r["old"] == r["new"]) == count,
            arch,
            "SASS",
        )
        check(
            sum(not r["old"] and "AdjacentPasses" in r["kernel"] for r in rows) == 1,
            arch,
            "new grid",
        )


def process(spec, out):
    kit, run, gpu, n, seed = [spec[k] for k in ("kit", "run", "gpu", "turns", "seed")]
    p = ROOT / "samples" / run / gpu
    log = (p / "test.log").read_text()
    check(
        log.rstrip().endswith(
            "all stages restored signals, canaries intact and outputs identical"
        ),
        run,
        gpu,
        "correctness",
    )
    if kit == "proof":
        check(log.count("matched signals restored") == 6, run, gpu, "edges")
        for k, r, i in [
            (k, r, i) for k, r in [(4096, 12275), (5120, 17395)] for i in [2, 5, 8]
        ]:
            check(
                f"edge K{k} p{i} offset7 rows{r} segments4 gelu signed-zeros-subnormals-nonfinite matched signals restored"
                in log,
                run,
                gpu,
                k,
                i,
            )
    groups = defaultdict(lambda: defaultdict(dict))
    props = {}
    for r in csv.DictReader((p / "run.csv").open()):
        op = r["op"]
        rows, k, passes, available, tile, ctas, cuts, workspace, sms, turn = [
            int(r[f])
            for f in "rows k passes available tile_rows ctas cuts workspace sm_count turn".split()
        ]
        key = (op, rows, k, passes)
        check(
            tile in (64, 128)
            and 2 <= passes <= 8
            and ctas > 0
            and k % 256 == 0
            and rows > 0,
            key,
        )
        tiles = ((rows * (2 if op == "gate" else 1)) + tile - 1) // tile
        steps = k // 256
        check(
            cuts == sum(i * tiles * steps // ctas % steps != 0 for i in range(1, ctas)),
            run,
            gpu,
            key,
            "cut",
        )
        check(workspace == passes * ctas * 64 * tile * 4, key, "slots")
        active = l2 = ""
        if kit == "proof":
            active, l2 = int(r["active"]), int(r["l2"])
            check(
                active
                == int(
                    op == "gate" and tile == 64 and 0 < l2 < 2 * rows * (k // 256) * 144
                ),
                key,
                "guard",
            )
            check(available == passes, key, "passes")
        info = (sms, l2, active, available, tile, ctas, cuts, workspace)
        check(props.setdefault(key, info) == info, run, gpu, key, "geometry")
        arm = r["arm"]
        us = float(r["us"])
        d = groups[key][arm]
        check(
            turn not in d and 0 <= turn < n and math.isfinite(us) and us > 0,
            run,
            gpu,
            key,
            "sample",
        )
        d[turn] = us
    check(
        set(groups) == set(ACTUAL if kit in ("proof", "pair") else SHAPES),
        run,
        gpu,
        "shape set",
    )
    summary = []
    for key, arms in sorted(groups.items()):
        check(
            set(arms) == set(ARMS[kit] + ["loop"])
            and all(len(t) == n for t in arms.values()),
            run,
            gpu,
            key,
            "coverage",
        )
        ctrl = arms["loop"]
        before = median(ctrl.values())
        sms, l2, active, available, tile, ctas, cuts, workspace = props[key]
        for arm in ARMS[kit]:
            data = arms[arm]
            after = median(data.values())
            ratios = [ctrl[i] / data[i] for i in range(n)]
            gain = 100 * (median(ratios) - 1)
            extra = (
                (workspace - workspace // key[3]) if kit == "proof" and active else 0
            )
            out.writerow(
                [
                    run,
                    kit,
                    gpu,
                    seed,
                    n,
                    *key,
                    available,
                    sms,
                    l2,
                    tile,
                    ctas,
                    cuts,
                    active,
                    extra,
                    arm,
                    f"{before:.3f}",
                    f"{after:.3f}",
                    f"{gain:.3f}",
                    f"{100 * (min(ratios) - 1):.3f}",
                    f"{100 * (max(ratios) - 1):.3f}",
                    sum(x > 1 for x in ratios),
                ]
            )
            if active == 1 and arm == "selected":
                summary.append((key, gain, median(ratios)))
    if summary:
        print(
            run,
            gpu,
            "selected",
            len(summary),
            "geomean %.2f%%, worst %.2f%%, best %.2f%%"
            % (
                100 * (geometric_mean(x[2] for x in summary) - 1),
                min(x[1] for x in summary),
                max(x[1] for x in summary),
            ),
            file=sys.stderr,
        )
    return sum(len(arm) for g in groups.values() for arm in g.values())


if __name__ == "__main__":
    validate()
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(
        "run kit gpu seed turns op output_rows k passes available sms l2_bytes tile_rows ctas cuts active selected_added_partial_bytes arm loop_us arm_us paired_speedup_pct worst_turn_pct best_turn_pct faster_turns".split()
    )
    count = sum(process(r, out) for r in PLAN["runs"])
    print("All checks passed for", count, "individual timings.", file=sys.stderr)
