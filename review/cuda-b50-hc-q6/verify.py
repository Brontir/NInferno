"""Audit the raw samples and sources. Reproduce cells.csv with only Python 3."""

import csv, hashlib, math, re, sys, tarfile, json, itertools
from collections import defaultdict
from pathlib import Path
from statistics import median, geometric_mean

ROOT = Path(__file__).resolve().parent
PLAN = {
    "screen": (
        7,
        82901,
        ["RTX_3090", "RTX_4090", "RTX_5080"],
        "ebcb9a0926269767697e82507a337302c7c769bedfb372667fc0eea53f3cafd6",
    ),
    "real": (
        9,
        83077,
        ["RTX_3090", "RTX_4070_Ti", "RTX_4090", "RTX_5080"],
        "26688cba58cf4992336d69a2ddb10a34f0244280466bf8ed63318914152573ef",
    ),
    "confirm": (
        11,
        83839,
        ["RTX_3060", "RTX_3080", "RTX_4070_Ti"],
        "8cf0c5b82dc2987060b2918453c0f9bbff044e8d38462b13670db6d703ed01ff",
    ),
}


def check(ok, *args):
    if not ok:
        raise ValueError(args)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def kit(stage):
    p = ROOT / "kits" / (stage + ".tgz")
    check(digest(p.read_bytes()) == PLAN[stage][3], stage, "digest")
    with tarfile.open(p) as a:
        files = {}
        for m in a.getmembers():
            check(
                m.isfile()
                and m.name not in files
                and not m.name.startswith("/")
                and ".." not in m.name
                and not m.name.endswith(".bin"),
                stage,
                m.name,
            )
            files[m.name] = a.extractfile(m).read()
    sums = files.pop("files.sha256").decode().splitlines()
    check(
        sorted(sums) == sorted(digest(v) + "  " + k for k, v in files.items()),
        stage,
        "files",
    )
    if stage == "screen":
        check(b"-rdc=true" in files["run.sh"], stage, "RDC")
        return
    check(
        b"rdc=true" in files["run.sh"] and b"rdc=false" in files["run.sh"], stage, "RDC"
    )
    check(
        digest(files["parent.cu"])
        == "32a74717e86eefd3aad7f3528a08f0739c9c8fef76040925fdaad792c5952291",
        stage,
        "parent",
    )
    check(
        digest(files["production.cu"])
        == (
            "7fbc391409bc1a7c576280b6975c5b203f9c421eb9e443abee76a8dc0d586f97"
            if stage == "real"
            else "64e050091c3689206ea9b82431786eadc5027ea86e6f622c719828deed3d087e"
        ),
        stage,
        "proposal",
    )
    source = files["production.cu"]
    for start, stop in [
        (b"template <Fmt F, bool Packed = false>", b"// The values 2 pair"),
        (
            b"// The up projection on tensor cores.",
            b"// Four adjacent values of an FP32 activation",
        ),
    ]:
        check(
            source[source.index(start) : source.index(stop)] in files["decode.cuh"],
            stage,
            start,
        )
    check(
        (b"&& !NINFERNO_HAS_PDL;" in files["decode.cuh"]) == (stage == "confirm"),
        stage,
        "PDL",
    )
    return json.loads(files["manifest.json"])[1:]


def parse(stage, gpu, tensors):
    pairs, seed, _, _ = PLAN[stage]
    base = ROOT / "samples" / stage / gpu
    log = (base / "test.log").read_text(encoding="utf-8")
    pdl = gpu.startswith("RTX_5")
    early = stage == "screen"
    check(
        "FAIL" not in log
        and "device=NVIDIA GeForce " + gpu.replace("_", " ") in log
        and f"pairs={pairs} seed={seed}" in log,
        stage,
        gpu,
        "identity",
    )
    if early:
        jobs = ["Q4_K", "Q5_K", "Q6_K"]
        widths = [1, 2, 4, 6, 8, 12, 16]
    else:
        jobs = ["mix", "up"]
        widths = list(range(1, 9))
        check(
            "PASS codes=67108864" in log and f"pdl={int(pdl)}" in log,
            stage,
            gpu,
            "codes",
        )
        for s in tensors:
            check(
                f"verified {s['file']} {s['bytes']} {s['sha256']}" in log,
                gpu,
                "weights",
            )
    keys = list(itertools.product(jobs, widths, ["cold", "warm"]))
    group = defaultdict(lambda: defaultdict(dict))
    with (base / "run.csv").open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            k = r["format" if early else "phase"], int(r["T"]), r["cache"]
            trial = int(r["trial"])
            val = float(r["us"])
            arm = r["label"]
            check(
                k in keys and r["hidden"] == "2048" and math.isfinite(val) and val > 0,
                stage,
                gpu,
                k,
            )
            check(
                trial not in group[k][arm] and 0 <= trial < 2 * pairs,
                stage,
                gpu,
                k,
                trial,
            )
            group[k][arm][trial] = val
    check(set(group) == set(keys), stage, gpu, "matrix")
    for k in keys:
        job, T, cache = k
        if early:
            arms = (
                "AB"
                + ("CD" if not pdl and T <= 8 else "")
                + ("EF" if T >= 4 else "")
                + ("G" if pdl else "")
                + ("H" if pdl and T >= 4 else "")
            )
        else:
            arms = "AB" + ("C" if not pdl else "") + ("E" if T >= 2 else "")
        check(
            f"PASS {job} T={T} arms={len(arms)} depth=32" in log,
            stage,
            gpu,
            k,
            "validation",
        )
        raw = group[k]
        check(
            set(raw) == set(arms) and all(len(r) == 2 * pairs for r in raw.values()),
            stage,
            gpu,
            k,
            "arms",
        )
        times = {
            arm: [(p[2 * i] + p[2 * i + 1]) / 2 for i in range(pairs)]
            for arm, p in raw.items()
        }

        def gain(a, b):
            return median(x / y for x, y in zip(times[a], times[b]))

        ctrl = max((x for x in "ACE" if x in arms), key=lambda x: gain("A", x))
        for arm in arms:
            yield (
                stage,
                gpu,
                job,
                T,
                cache,
                int(not early and not pdl),
                pairs,
                arm,
                median(times["A"]),
                median(times[arm]),
                gain("A", arm),
                ctrl,
                median(times[ctrl]),
                gain(ctrl, arm),
                sum(x > y for x, y in zip(times["A"], times[arm])),
                sum(x > y for x, y in zip(times[ctrl], times[arm])),
            )


def main():
    sys.stdout.reconfigure(newline="")
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(
        "stage gpu job tokens cache admitted pairs arm stock_us arm_us vs_stock control control_us vs_control wins_stock wins_control".split()
    )
    stats = defaultdict(list)
    for stage, (_, _, gpus, _) in PLAN.items():
        tensors = kit(stage)
        for gpu in gpus:
            for row in parse(stage, gpu, tensors):
                w.writerow([f"{v:.8f}" if isinstance(v, float) else v for v in row])
                if row[7] == "B" and stage != "screen":
                    for label in [
                        stage + "/" + gpu,
                        "Serial" if row[5] else "Excluded",
                    ]:
                        stats[label, row[2], row[4]].append(row)
    for k, rows in sorted(stats.items()):
        print(
            *k,
            len(rows),
            *(
                f"{geometric_mean(r[i] for r in rows):.4f}x min {min(r[i] for r in rows):.4f} >=5% {sum(r[i] >= 1.05 for r in rows)}"
                for i in [10, 13]
            ),
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
