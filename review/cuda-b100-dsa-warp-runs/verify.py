"""Validate the Mistral 5 DSA selector runs and emit every measured cell."""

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
    for name in ("test", "portable", "proof"):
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

            manual = f.extractfile("score.cuh").read()
            if name == "test":
                stock = manual
                pilot = f.extractfile("bench.cuh").read()
            require(stock == manual, name, "stock kernel")
            if name == "portable":
                require(
                    pilot == f.extractfile("bench.cuh").read(), "pilot sources differ"
                )
    seen = set()
    for r in csv.DictReader((root / "windows.csv").open()):
        k = tuple(r[h] for h in ("arch", "kernel", "pair"))
        equal = (
            r["actual_sha256"] == r["reference_sha256"]
            and r["actual_size"] == r["reference_size"]
        )
        require(k not in seen and equal and r["same_text"] == "1", k)
        seen.add(k)
    require(len(seen) == 12, "compiler comparison count")


def split(n, cols, sm):
    # Recompute the shipped split law, in units of score rows and SM waves.
    win = math.ceil(cols / sm) * (n + 4096) - 8192
    answer = 1
    for waves in range(1, 5):
        chunks = min(waves * sm // cols, math.ceil(n / 4096))
        if chunks < 2:
            continue
        keys = math.ceil(n / (chunks * 1024)) * 1024
        walk = math.ceil(cols * chunks / sm) * (keys + 4096)
        if walk < win:
            win = walk
            answer = math.ceil(n / keys)
    return answer


def active(k, sm):
    h, t, n, m = k
    tile = max(1, min(t, (128 << 20) // (4 * n)))
    return sum(
        cols
        for i in range(0, t, tile)
        for cols in [min(t - i, tile)]
        if n > 8192 and split(n, cols, sm) == 1
    )


def shapes(proof):
    extra = (
        [(4, 1, 32768, 1), (4, 16, 121000, 1), (4, 257, 8192, 1), (4, 513, 40001, 0)]
        if proof
        else []
    )
    timed = [
        (4, 256, n, m)
        for n in (
            [8193, 12288, 16384, 32768, 65536, 121000]
            if proof
            else [8193, 16384, 32768, 65536, 121000]
        )
        for m in (3, 1)
    ]
    timed += [
        (4, 4096, n, 1)
        for n in (
            [8193, 12288, 16384, 32768, 65536, 121000, 240000]
            if proof
            else [16384, 32768, 121000]
        )
    ]
    return extra + timed, timed


def variants(proof, mode):
    return (
        ["stock", "candidate"] if proof else ["stock", "eight", "runs", "pool", "both"]
    )


def audit(log, proof):
    cases = [
        (8193, 2048),
        (32768, 4097),
        (32769, 32768),
        (121000, 2048),
        (132073, 31999),
    ]
    if proof:
        cases += [(131081, 131080), (98304, 1)]
    expected = [
        f"host n={n} top={top} x10 x{2 if proof else 5} equal" for n, top in cases
    ]
    require(
        [l for l in log.splitlines() if l.startswith("host ")] == expected,
        "host oracle",
    )


def cells(kit, gpu, cycles, seed, cuda):
    folder = root / "samples" / kit / gpu
    log = (folder / "test.log").read_text()
    raw = list(csv.DictReader((folder / "run.csv").open()))
    sms = int(raw[0]["sms"])
    proof = kit == "proof"
    require("FAIL:" not in log and log.strip().endswith("all index sets equal"), folder)
    if "BUILD cuda134" in log:
        require(cuda == "13.4.59" and "V13.4.59" in log, folder)
    else:
        require(cuda == "12.8.93", folder)
    audit(log, proof)
    logs = []
    for f in re.findall(
        r"^(?:H=(\d+) )?T=(\d+) prior=(\d+) mode=(\d+) unsplit=(\d+) unchanged=(\d+) equal$",
        log,
        re.M,
    ):
        h, t, p, m, yes, no = map(int, (f[0] or 4,) + f[1:])
        k = h, t, t + p, m
        require(yes + no == t and active(k, sms) == yes, k, yes, no)
        logs.append(k)
    check, timed = shapes(proof)
    require(logs == check, folder, "checks")
    data = defaultdict(lambda: defaultdict(dict))
    order = defaultdict(list)
    props = {}
    for r in raw:
        h, t, p, m = map(int, (r["heads"], r["t"], r["prior"], r["mode"]))
        k = h, t, t + p, m
        j, arm, us = int(r["turn"]), r["arm"], float(r["us"])
        require(
            int(r["top"]) == 2048
            and int(r["sms"]) == sms
            and arm in variants(proof, m)
            and k in timed
            and int(r["unsplit"]) == active(k, sms)
            and j not in data[k][arm]
            and math.isfinite(us)
            and us > 0,
            r,
        )
        attrs = (r["regs"], r["local"])
        require(props.setdefault((h, arm), attrs) == attrs, r)
        order[k, j].append(arm)
        data[k][arm][j] = us
    require(list(data) == timed, folder)
    for k in timed:
        h, t, n, m = k
        arms = variants(proof, m)
        expected = set(range(2 * cycles))
        for arm in arms:
            require(set(data[k][arm]) == expected, folder, k, arm)
        for j in range(0, 2 * cycles, 2):
            require(order[k, j] == order[k, j + 1][::-1], folder, k, j)
        pairs = {
            arm: [(d[j] + d[j + 1]) / 2 for j in range(0, 2 * cycles, 2)]
            for arm, d in data[k].items()
        }
        for arm in arms[1:]:
            refs = ["stock"]
            for ref in refs:
                gain = [100 * (a / b - 1) for a, b in zip(pairs[ref], pairs[arm])]
                yield dict(
                    kit=kit,
                    gpu=gpu,
                    nvcc=cuda,
                    sms=sms,
                    cycles=cycles,
                    seed=seed,
                    heads=h,
                    t=t,
                    keys=n,
                    mode=m,
                    active=active(k, sms),
                    stage="alone" if m & 2 else "combined",
                    reference=ref,
                    arm=arm,
                    stock_us=round(median(pairs[ref]), 4),
                    arm_us=round(median(pairs[arm]), 4),
                    gain=round(median(gain), 4),
                    worst=round(min(gain), 4),
                    best=round(max(gain), 4),
                    wins=sum(v > 0 for v in gain),
                    regs_stock=props[h, ref][0],
                    regs_after=props[h, arm][0],
                    local_stock=props[h, ref][1],
                    local_after=props[h, arm][1],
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
