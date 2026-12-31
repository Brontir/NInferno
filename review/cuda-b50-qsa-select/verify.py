"""Verify every expected selector measurement and emit the per-arm cell medians."""

import csv
import hashlib
import math
import re
import sys
import tarfile
from collections import defaultdict
from pathlib import Path
from statistics import median, geometric_mean

ROOT = Path(__file__).resolve().parent
RUNS = {
    "screen": ["RTX_3090", "RTX_4090", "RTX_5080"],
    "s2": ["RTX_3090", "RTX_4090", "RTX_5080"],
    "proof": ["RTX_3090", "RTX_4070_Ti", "RTX_4090", "RTX_5080", "RTX_5090"],
}
KITS = {
    "screen": "1144b939cef220186897a204a42d9f3ec67b71f83e672279f4fcc76a977dda68",
    "s2": "82a67c54010842da208c026eb917d301b42649defca80f259db6e538810c8bd6",
    "proof": "2df4a8d05d7aaa86d26b1b705e4e2dac57ab3302b1b30a2baedf044d77750006",
}
SM = {
    "RTX_3090": 86,
    "RTX_4070_Ti": 89,
    "RTX_4090": 89,
    "RTX_5080": 120,
    "RTX_5090": 120,
}
PLAN = {
    "screen": (
        81877,
        7,
        [768, 1536, 3072, 6144, 8192, 16384, 32768, 65536],
        "PASS 144 audits 144 timed 3456 bitmap comparisons",
    ),
    "s2": (
        81889,
        7,
        [513, 1024, 2048, 2049, 4096, 4097, 8192, 8193, 16384, 16385, 32768, 65536],
        "PASS 144 audits 216 timed 4608 bitmap comparisons",
    ),
    "proof": (
        81917,
        9,
        [
            517,
            768,
            1024,
            1025,
            1536,
            2048,
            2049,
            3057,
            4096,
            4097,
            6171,
            8192,
            8193,
            16384,
            16553,
            32768,
        ],
        "PASS 204 audits 368 timed 80 chains 4080 bitmap comparisons",
    ),
}


def check(test, *msg):
    if not test:
        raise ValueError(msg)


def kit(name):
    f = ROOT / "kits" / (name + ".tgz")
    check(hashlib.sha256(f.read_bytes()).hexdigest() == KITS[name], name, "digest")
    with tarfile.open(f) as a:
        allfiles = a.getmembers()
        files = {m.name: a.extractfile(m).read() for m in allfiles if m.isfile()}
        check(len(files) == len(allfiles), name, "duplicate or non-file")
    sums = files.pop("files.sha256").decode().splitlines()
    for k in files:
        check(not k.startswith("/") and ".." not in k, name, k)
    check(
        sorted(sums)
        == sorted(hashlib.sha256(v).hexdigest() + "  " + k for k, v in files.items()),
        name,
        "inventory",
    )
    check(b"-rdc=false" in files["run.sh"], name, "flags")
    if name == "proof":
        check(
            hashlib.sha256(files["src/ops/qwen4_qsa/index.cu"]).hexdigest()
            == "1402a063d1b22346807b8324617f5f624b34a495dd09090749b42410d558ed82",
            name,
            "source",
        )


def read(name, gpu):
    seed, rounds, caps, last = PLAN[name]
    base = ROOT / "samples" / name / gpu
    log = (base / "test.log").read_text(encoding="utf-8")
    d = re.search(r"device=(.+) sm=(\d+) sms=(\d+) seed=(\d+) rounds=(\d+)", log)
    check(
        d
        and gpu[4:8] in d[1]
        and int(d[2]) == SM[gpu]
        and int(d[4]) == seed
        and int(d[5]) == rounds,
        name,
        gpu,
        "identity",
    )
    check(last in log and "FAIL" not in log, name, gpu, "audit")
    expected = {
        (n, w, 1, t, (w + t) % 4)
        for n in caps
        for w in (1, 8, 128)
        for t in (0, 1, 2, 3, 4, 9)
    }
    if name == "proof":
        expected |= {
            (n, w, b, t, (n + w) % 4)
            for n in caps
            for w, b in ((1, 1), (4, 4), (8, 1), (17, 1), (128, 1))
            for t in (12, 13)
        }
    grouped = defaultdict(lambda: defaultdict(dict))
    with (base / "run.csv").open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            key = tuple(int(r[p]) for p in ("pools", "width", "batch", "kind", "tail"))
            n, w, b, t, z = key
            arm = r["arm"]
            i = int(r["round"])
            check(
                key in expected
                and int(r["seed"]) == seed
                and int(r["nodes"]) == (4 if w * b > 32 else 16),
                name,
                gpu,
                key,
            )
            check(
                0 <= i < rounds and arm not in grouped[key][i], name, gpu, key, i, arm
            )
            x, y = float(r["first"]), float(r["last"])
            check(
                all(math.isfinite(a) and a > 0 for a in (x, y)), name, gpu, key, i, arm
            )
            grouped[key][i][arm] = (x + y) / 2
    check(set(grouped) == expected, name, gpu, "case set")
    for key, round_map in sorted(grouped.items()):
        n, w, b, t, z = key
        arms = "AB" if t == 13 else "ABCD" if name == "proof" else "ABCDEFGH"
        check(
            len(round_map) == rounds
            and all(set(timing) == set(arms) for timing in round_map.values()),
            gpu,
            key,
            "incomplete",
        )
        times = list(round_map.values())

        def ratio(a, c):
            return median(timing[a] / timing[c] for timing in times)

        relative = {a: ratio("A", a) for a in arms}
        med = {a: median(timing[a] for timing in times) for a in arms}
        controls = "A" if t == 13 else "AC" if name == "proof" else "AG"
        extra = "ACD" if name == "proof" and t != 13 else controls
        best = max(controls, key=relative.get)
        strong = max(extra, key=relative.get)
        phase = "chain" if t == 13 else "scored" if t == 12 else "fixture"
        for a in arms:
            yield (
                name,
                gpu,
                *key,
                phase,
                int(n <= 16384),
                a,
                rounds,
                med["A"],
                med[a],
                relative[a],
                best,
                med[best],
                ratio(best, a),
                strong,
                med[strong],
                ratio(strong, a),
                sum(timing[best] > timing[a] for timing in times),
            )


def main():
    fields = "phase gpu pools width batch kind tail workload eligible arm rounds before_us arm_us vs_stock control control_us vs_control strong strong_us vs_strong wins".split()
    sys.stdout.reconfigure(newline="")
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(fields)
    stats = defaultdict(list)
    for name in PLAN:
        kit(name)
        for gpu in RUNS[name]:
            for row in read(name, gpu):
                w.writerow([f"{v:.8f}" if isinstance(v, float) else v for v in row])
                if name == "proof" and row[9] == "B":
                    for label in ("ALL", gpu):
                        stats[row[7], row[8], label].append(dict(zip(fields, row)))
    for k, c in sorted(stats.items()):
        v = [r["vs_control"] for r in c]
        print(
            k,
            len(c),
            "stock / control / min / >=5% / strong",
            "%.4f %.4f %.4f %d %.4f"
            % (
                geometric_mean(r["vs_stock"] for r in c),
                geometric_mean(v),
                min(v),
                sum(x >= 1.05 for x in v),
                geometric_mean(r["vs_strong"] for r in c),
            ),
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
