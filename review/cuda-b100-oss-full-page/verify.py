"""Validate the gpt-oss full attention runs and emit every measured cell."""

from pathlib import Path
import csv, hashlib, json, math, re, sys, tarfile
from collections import defaultdict
from statistics import median

root = Path(__file__).parent


def require(ok, *info):
    if not ok:
        raise ValueError(info)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def validate():
    hashes = root / "SHA256SUMS"
    if hashes.exists():
        for line in hashes.read_text().splitlines():
            h, name = line.split("  ", 1)
            require(digest((root / name).read_bytes()) == h, name)
    for name in ("test", "peak", "slab", "proof", "fixed", "hold"):
        with tarfile.open(root / "kits" / (name + ".tgz")) as f:
            members = f.getmembers()
            require(
                all(
                    m.isfile() and ".." not in m.name and not Path(m.name).is_absolute()
                    for m in members
                ),
                name,
            )
            files = f.extractfile("files.sha256").read().decode().splitlines()
            require(len(files) + 1 == len(members), name)
            for line in files:
                h, p = line.split("  ", 1)
                require(digest(f.extractfile(p).read()) == h, name, p)

            baseline = f.extractfile(
                "inc/ops/softmax_attention/gemma4/kernel.cuh"
            ).read()
            if name == "test":
                old = baseline
            require(old == baseline, name, "stock kernel")
            if name == "fixed":
                frozen = {
                    m.name: f.extractfile(m).read()
                    for m in members
                    if m.name not in ("run.sh", "files.sha256")
                }
            if name == "hold":
                require(
                    frozen
                    == {
                        m.name: f.extractfile(m).read()
                        for m in members
                        if m.name not in ("run.sh", "files.sha256")
                    },
                    "held-out kit changed",
                )
    seen = set()
    for r in csv.DictReader((root / "windows.csv").open()):
        k = tuple(r[h] for h in ("arch", "g", "coded", "chain", "reference"))
        require(
            r["same_text"] == "1"
            and r["reference_size"] == r["actual_size"]
            and r["reference_sha256"] == r["actual_sha256"]
            and k not in seen,
            k,
        )
        seen.add(k)
    require(len(seen) == 57, "expected 57 compiler comparisons")


def shapes(kit):
    if kit == "test":
        return [(8, t, p, m) for t, p, m in [(79, 121, 1), (779, 3123, 3)]], [
            (8, t, p, 1)
            for t, p in [
                (1024, 4096),
                (2048, 8192),
                (4096, 0),
                (4096, 16384),
                (4096, 28672),
            ]
        ]
    checked, timed = [], []
    if kit in ("peak", "slab"):
        extra = [
            (79, 121, 1),
            (779, 3123, 5 if kit == "slab" else 3),
            (77, 4095, 9),
            (131, 987, 0),
        ]
        cases = (
            [(1024, 8192, 1)]
            + ([(2048, 8209, 0)] if kit == "slab" else [])
            + [(4096, 16384, 1), (4096, 28672, 1)]
        )
        groups = [8]
    else:
        extra = [
            (17, 63, 1),
            (32, 128, 0),
            (779, 3123, 5),
            (77, 4095, 9),
            (131, 987, 0),
            (257, 61, 13),
        ]
        cases = [
            (512, 24576, 1),
            (1024, 24576, 1),
            (2048, 8191, 0),
            (4096, 0, 1),
            (4095, 19873, 1),
            (4096, 12288, 1),
            (4096, 28672, 1),
        ]
        groups = [8, 4, 16]
    for g in groups:
        rows = [
            (g, t, p, m + f)
            for t, p, m in (cases if g == 8 else [(4096, 12288, 1)])
            for f in (0, 32)
        ]
        checked.extend((g, t, p, m + f) for t, p, m in extra for f in (0, 32))
        checked.extend(rows)
        timed.extend(rows)
    return checked, timed


def cells(kit, gpu, cycles, seed, cuda):
    folder = root / "samples" / kit / gpu
    log = (folder / "test.log").read_text()
    raw = list(csv.DictReader((folder / "run.csv").open()))
    sms = int(raw[0]["sms"])
    cc = {"2": 75, "3": 86, "4": 89, "5": 120}[gpu[4]]
    chain = cc >= 120
    require("FAIL:" not in log and log.strip().endswith("calls equal"), folder)
    if "BUILD cuda134" in log:
        require(cuda == "13.4.59" and "V13.4.59" in log, folder)
    elif cc >= 120:
        require(False, "unrecognized Blackwell toolchain")
    arms = ("low", "stock") + {
        "test": ("pair", "weave"),
        "slab": ("direct", "trim"),
        "peak": ("direct", "packed"),
    }.get(kit, ("candidate",))
    if chain:
        arms += ("chain",) + tuple("chain_" + n for n in arms[2:])
    checks = []
    for fields in re.findall(
        r"^(?:G=(\d+) )?T=(\d+) prior=(\d+) mode=(\d+) bytes=(\d+) arms=(\d+) equal$",
        log,
        re.M,
    ):
        g, t, p, m, b, n = map(int, (fields[0] or 8,) + fields[1:])
        require(
            n == (3 if kit not in ("test", "peak", "slab") and m & 4 else len(arms))
            and b == t * g * (4 if g == 16 else 8) * 64 * 2,
            folder,
            fields,
        )
        checks.append((g, t, p, m))
    check, timed = shapes(kit)
    if kit == "test":
        check += timed
    require(checks == check, folder, "checks")
    data = defaultdict(lambda: defaultdict(dict))
    order = defaultdict(list)
    props = {}
    for r in raw:
        g, m, t, p = map(int, (r.get("group", 8), r["mode"], r["t"], r["prior"]))
        key = (g, t, p, m)
        j, arm, us = int(r["turn"]), r["arm"], float(r["us"])
        require(
            int(r["sms"]) == sms
            and arm in arms
            and key in timed
            and j not in data[key][arm]
            and math.isfinite(us)
            and us > 0,
            r,
        )
        attrs = (r["ctas"], r["regs"], r["local"])
        require(
            props.setdefault((g, m // 32, arm), attrs) == attrs and int(attrs[0]) > 0, r
        )
        order[key, j].append(arm)
        data[key][arm][j] = us
    require(list(data) == timed, folder)
    for key in timed:
        g, t, p, m = key
        expected = set(range(2 * cycles))
        for arm in arms:
            require(set(data[key][arm]) == expected, folder, key, arm)
        for j in range(0, 2 * cycles, 2):
            require(order[key, j] == order[key, j + 1][::-1], folder, key, j)
        pairs = {
            arm: [(d[j] + d[j + 1]) / 2 for j in range(0, 2 * cycles, 2)]
            for arm, d in data[key].items()
        }
        time = 1.5 if cc < 89 else 1.64 if cc < 120 else 1.7
        hk = 4 if g == 16 else 8
        low = math.ceil(hk * math.ceil(t * g / 128) / sms)
        r = hk * math.ceil(t * g / 256) / sms
        cost = time * math.ceil(r)
        auto = (
            "chain"
            if chain and max(1, r) * 1.02 * time < min(low, cost)
            else ("stock" if cost < low else "low")
        )
        controls = [a for a in ("low", "stock", "chain") if a in pairs]
        best = min(controls, key=lambda a: median(pairs[a]))
        for arm in arms:
            if arm in controls:
                continue
            ref = "chain" if arm.startswith("chain") else "stock"
            changed = ref == auto and (
                kit not in ("fixed", "repeat", "hold") or ref != "chain" or m >= 32
            )

            def us(a):
                return round(median(pairs[a]), 4) if a in pairs else ""

            def gains(name):
                return [100 * (a / b - 1) for a, b in zip(pairs[name], pairs[arm])]

            dr = gains(best)
            greedy = [
                100 * (min(pairs[c][j] for c in controls) / pairs[arm][j] - 1)
                for j in range(cycles)
            ]
            yield dict(
                kit=kit,
                gpu=gpu,
                nvcc=cuda,
                sms=sms,
                cycles=cycles,
                seed=seed,
                g=g,
                t=t,
                prior=p,
                mode=m,
                codec=("BF16" if m >= 32 else "INT8" if cc < 89 else "E4M3"),
                arm=arm,
                auto=auto,
                selected=int(ref == auto),
                changed=int(changed),
                best=best,
                low_us=us("low"),
                stock_us=us("stock"),
                chain_us=us("chain"),
                before_us=us(best),
                arm_us=us(arm),
                gain=round(median(dr), 4),
                gain_same=round(median(gains(ref)), 4),
                gain_oracle=round(median(greedy), 4),
                worst=round(min(dr), 4),
                best_pair=round(max(dr), 4),
                wins=sum(v > 0 for v in dr),
                regs_stock=props[g, m // 32, ref][1],
                regs_after=props[g, m // 32, arm][1],
                local_stock=props[g, m // 32, ref][2],
                local_after=props[g, m // 32, arm][2],
            )


def main():
    validate()
    runs = json.loads((root / "runs.json").read_text())
    require(len({(r[0], r[1]) for r in runs}) == len(runs), "repeated dataset")
    records = [cell for run in runs for cell in cells(*run)]
    writer = csv.DictWriter(
        sys.stdout, fieldnames=records[0].keys(), lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(records)


if __name__ == "__main__":
    main()
