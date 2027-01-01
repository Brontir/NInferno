"""Validate the Mistral 5 sparse attention runs and emit every measured cell."""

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
    for name in ("test", "proof", "chain"):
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
            block = f.extractfile("bench.cuh").read()
            if name == "proof":
                source = block
            if name == "chain":
                require(source == block, "chain and proof kernels differ")
            if name == "test":
                reference = block.split(b"// A part of one column")[1]
            else:
                require(
                    reference
                    == block.split(b"// A part of one column")[1].replace(
                        b"previous_kernel", b"sparse_attention_kernel"
                    ),
                    "baseline",
                )
    seen = set()
    for r in csv.DictReader((root / "windows.csv").open()):
        k = tuple(r[h] for h in ("nvcc", "arch", "coded", "full_rows", "pair"))
        require(
            r["same_text"] == "1"
            and r["reference_size"] == r["actual_size"]
            and r["reference_sha256"] == r["actual_sha256"]
            and k not in seen,
            k,
        )
        seen.add(k)
    require(len(seen) == 22, "expected 22 comparisons")


def shapes(kit):
    if kit == "chain":
        return [], [
            (t, 16, p, 2048, mode)
            for t, p, mode in [
                (1, 32767, 1),
                (16, 32752, 1),
                (400, 60000, 0),
                (4096, 0, 1),
                (4096, 28672, 1),
                (4096, 116904, 1),
            ]
        ]
    pilot = kit == "test"

    def mini(t, p, m):
        return t, 16, p, 2048, m

    extra = [
        (44, 13, 8192, 2048, 13),
        (401, 15, 4096, 513, 4),
        (77, 14, 12285, 1033, 5),
    ]
    timed = []
    if not pilot:
        extra += [
            (26, 1, 4096, 513, 31),
            (44, 4, 12191, 4097, 28),
            (513, 8, 4097, 1023, 21),
            (192, 16, 10973, 2048, 29),
            (411, 16, 6759, 2048, 21),
        ]
        timed += [
            (128, 1, 8192, 2048, 1),
            (400, 8, 8192, 2048, 1),
            (400, 12, 8192, 2048, 0),
            (400, 13, 8192, 2048, 1),
        ]
    timed += [mini(1, 32767 if pilot else 32768, 1)]
    if not pilot:
        timed += [mini(4, 8192, 0), mini(8, 65536, 1)]
    timed += [
        mini(16, 32767, 1),
        mini(128, 8192, 0),
        mini(400, 60000, 1),
        mini(1024, 32768, 3),
        mini(4096, 0, 1),
    ]
    if not pilot:
        timed += [mini(4096, 12288, 0)]
    timed += [mini(4096, 28672, 1), mini(4096, 116904, 1)]
    return extra, timed


def cells(kit, gpu, cycles, seed, cuda):
    folder = root / "samples" / kit / gpu
    log = (folder / "test.log").read_text()
    raw = list(csv.DictReader((folder / "run.csv").open()))
    sms = int(raw[0]["sms"])

    def splits(t):
        return min(16, (2 * sms + t - 1) // t)

    require(
        "FAIL:" not in log
        and log.strip().endswith("all sparse attention arms matched"),
        folder,
    )
    if "BUILD cuda134" in log:
        require(cuda == "13.4.59" and "V13.4.59" in log, folder)
    checks = []
    for fields in re.findall(
        r"^T=(\d+) H=(\d+) prior=(\d+) top=(\d+) mode=(\d+) splits=(\d+) out=(\d+) partial=(\d+) equal$",
        log,
        re.M,
    ):
        t, h, p, k, m, s, b, o = map(int, fields)
        require(
            s == splits(t)
            and b == t * h * 512
            and o == (0 if s == 1 else t * h * s * 258 * 4),
            folder,
            fields,
        )
        checks.append((t, h, p, k, m))
    extra, timed = shapes(kit)
    require(checks == extra + timed, folder)
    arms = (
        ("stock", "ahead", "split", "private")
        if kit == "test"
        else ("stock", "candidate")
    )
    if kit == "chain":
        arms = ("stock", "candidate", "full_stock", "full_candidate", "select")
    data = defaultdict(lambda: defaultdict(dict))
    order = defaultdict(list)
    props = {}
    for r in raw:
        key = tuple(int(r[b]) for b in ("t", "heads", "prior", "top", "mode"))
        t, h, p, k, m = key
        arm = r["arm"]
        j = int(r["turn"])
        time = float(r["us"])
        require(
            arm in arms
            and key in timed
            and int(r["sms"]) == sms
            and int(r["splits"]) == splits(t),
            r,
        )
        require(
            0 <= j < 2 * cycles
            and j not in data[key][arm]
            and time > 0
            and math.isfinite(time),
            r,
        )
        attrs = (r["regs"], r["local"])
        require(props.setdefault((h > 12, arm), attrs) == attrs, r)
        order[key, j].append(arm)
        data[key][arm][j] = time
    require(list(data) == timed, folder)
    for key in timed:
        t, h, p, k, m = key
        expected = set(range(2 * cycles))
        for arm in arms:
            require(set(data[key][arm]) == expected, folder, key, arm)
        for j in range(0, 2 * cycles, 2):
            require(order[key, j] == order[key, j + 1][::-1], folder, key, j)
        pairs = {
            arm: [(d[j] + d[j + 1]) / 2 for j in range(0, 2 * cycles, 2)]
            for arm, d in data[key].items()
        }
        for arm in arms[1:]:
            if arm in ("full_stock", "select"):
                continue
            ref = "full_stock" if arm == "full_candidate" else "stock"
            base = pairs[ref]
            after = pairs[arm]
            gain = [100 * (a / b - 1) for a, b in zip(base, after)]
            yield dict(
                kit=kit,
                gpu=gpu,
                nvcc=cuda,
                sms=sms,
                cycles=cycles,
                seed=seed,
                t=t,
                heads=h,
                prior=p,
                top=k,
                mode=m,
                splits=splits(t),
                arm=arm,
                stock_us=round(median(base), 4),
                arm_us=round(median(after), 4),
                select_us=round(median(pairs["select"]), 4) if kit == "chain" else "",
                sparse_share=round(
                    100 * median(pairs["stock"]) / median(pairs["full_stock"]), 4
                )
                if kit == "chain"
                else "",
                gain=round(median(gain), 4),
                worst=round(min(gain), 4),
                best=round(max(gain), 4),
                wins=sum(g > 0 for g in gain),
                regs_stock=props[h > 12, ref][0],
                regs_after=props[h > 12, arm][0],
                local_stock=props[h > 12, ref][1],
                local_after=props[h > 12, arm][1],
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
