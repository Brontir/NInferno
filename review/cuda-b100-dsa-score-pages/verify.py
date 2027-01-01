"""Validate the Mistral 5 DSA index scorer runs and emit every measured cell."""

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
    for name in ("test", "proof"):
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
            require(stock == manual, name, "stock kernel")
    seen = set()
    for r in csv.DictReader((root / "windows.csv").open()):
        k = tuple(r[h] for h in ("arch", "heads", "panels", "tiles", "pair"))
        equal = (
            r["actual_sha256"] == r["reference_sha256"]
            and r["actual_size"] == r["reference_size"]
        )
        changed = (
            k[0] == "120a"
            and k[1] in ("1", "2", "4")
            and k[2] == "1"
            and k[4] == "fallback"
        )
        require(
            k not in seen
            and equal == bool(int(r["same_text"]))
            and changed != equal
            and r["actual_size"] == r["reference_size"],
            k,
        )
        seen.add(k)
    require(len(seen) == 58, "compiler comparison count")


def active(k, sm):
    h, t, n, m = k
    tile = max(1, min(t, (128 << 20) // (4 * n)))
    short = 8 if h == 4 else 2
    return sum(
        cols
        for i in range(0, t, tile)
        for cols in [min(t - i, tile)]
        if n <= 2048 or cols > short
    )


def shapes(proof):
    allcases, timed = [], []
    for h in (4, 8):
        if proof:
            allcases.extend([(h, 1, 4096, 1), (h, 5, 4100, 1)])
        allcases.extend([(h, 9, 3081, 0), (h, 23, 2064, 1)])
        if proof:
            allcases.extend([(h, 17, 2579, 4), (h, 27, 8236, 9)])
        allcases.append((h, 129, 16134, 1))
        rows = [
            (h, 256, n, m)
            for n in ([4096, 16384, 32768, 121000] if proof else [4096, 32768, 121000])
            for m in (3, 1)
        ]
        if h == 4:
            if proof:
                rows.append((h, 400, 60400, 0))
            rows.extend(
                (h, 4096, n, 1)
                for n in (
                    [4096, 8192, 16384, 32768, 65536, 121000]
                    if proof
                    else [4096, 32768, 121000]
                )
            )
        allcases.extend(rows)
        timed.extend(rows)
    return allcases, timed


def variants(proof, m):
    if not proof:
        return ["stock", "matrix", "pipe", "pair"]
    return ["stock", "candidate"] if m & 2 else ["stock", "candidate", "runs", "both"]


def cells(kit, gpu, cycles, seed, cuda):
    folder = root / "samples" / kit / gpu
    log = (folder / "test.log").read_text()
    raw = list(csv.DictReader((folder / "run.csv").open()))
    sms = int(raw[0]["sms"])
    proof = kit in ("proof","repeat")
    require(
        "FAIL:" not in log and log.strip().endswith("all scores and index sets equal"),
        folder,
    )
    if "BUILD cuda134" in log:
        require(cuda == "13.4.59" and "V13.4.59" in log, folder)
    else:
        require(cuda == "12.8.93", folder)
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
            refs = ["stock", "runs", "candidate"] if arm == "both" else ["stock"]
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
