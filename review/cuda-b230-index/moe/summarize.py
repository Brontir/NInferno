"""Verify the complete graph timing grid and print the table in README.md."""
from collections import defaultdict
import csv
from pathlib import Path
import statistics as stat
import math
import sys

K_VALUES = (1024, 1056, 1088, 1536, 1984, 2048, 2080, 2112, 2560, 3072, 3520, 3584, 4032, 4064, 4096)
TOKEN_COUNTS = (1, 3, 4, 5, 8, 9, 16, 17, 24, 31, 32)
SAMPLES = 13
SEED = 57269


def group(k, t):
    if t <= 4:
        return "Diagonal"
    if k % 64:
        return "Odd step"
    return "Paired"


def cells(path):
    rows = defaultdict(lambda: defaultdict(dict))
    with path.open(newline="") as stream:
        for record in csv.DictReader(stream):
            k, t = int(record["k"]), int(record["rows"])
            assert record["format"] == "CTA" and int(record["seed"]) == SEED
            sample = int(record["sample"])
            arm = record["arm"]
            cell = rows[k, t][arm]
            assert sample not in cell
            a1, b1, b2, a2 = (float(record[x + "_us"]) for x in ("a1", "b1", "b2", "a2"))
            assert all(math.isfinite(x) and x > 0.0 for x in (a1, b1, b2, a2))
            cell[sample] = (0.5 * (a1 + a2), 0.5 * (b1 + b2))
    assert set(rows) == {(k, t) for k in K_VALUES for t in TOKEN_COUNTS}
    for (k, t), sides in rows.items():
        kind = group(k, t)
        trial = "D" if kind == "Paired" else "F"
        assert set(sides) == {"R", trial}
        assert all(sorted(side) == list(range(SAMPLES)) for side in sides.values())
        baseline = stat.median(a for side in sides.values() for a, _ in side.values())
        repeat = stat.median(b for _, b in sides["R"].values())
        new = stat.median(b for _, b in sides[trial].values())
        paired = stat.median(a / b for a, b in sides[trial].values())
        strict = min(paired, min(baseline, repeat) / new)
        yield kind, path.stem, k, t, baseline, new, paired, strict


def format_row(name, data):
    before, after, paired, strict = (stat.geometric_mean(r[i] for r in data) for i in range(4, 8))
    floor = min(r[7] for r in data)
    wins = sum(r[7] >= 1.05 for r in data)
    losses = sum(r[7] < 1.0 for r in data)
    return (f"| {name} | {before:.3f} | {after:.3f} | {paired:.3f}x | {strict:.3f}x "
            f"| {wins}/{len(data)} | {losses} | {floor:.3f}x |")


def report(files, original=Path(__file__).with_name("original-overlap.csv")):
    table = ["| Board or regime | Master us | Proposed us | Paired | Strict | >=1.05x | <1.0x | Floor |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    active = []
    controls = defaultdict(list)
    for path in files:
        board = []
        for record in cells(path):
            if record[0] == "Paired":
                board.append(record)
            else:
                controls[record[0]].append(record)
        table.append(format_row(path.stem.replace("_", " "), board))
        active.extend(board)
    table.append(format_row("All changes", active))
    table.append(format_row("Complete rounds", [r for r in active if r[2] % 512 == 0]))
    table.append(format_row("Partial rounds", [r for r in active if r[2] % 512 != 0]))
    for label, records in controls.items():
        table.append(format_row(label + " controls", records))
    worst = min(active, key=lambda x: x[7])
    table.append(f"\nWeakest changed point on {worst[1].replace('_', ' ')} at K={worst[2]}, "
                 f"T={worst[3]} measured {worst[7]:.4f}x.")
    if all(r[1].startswith("RTX_") for r in active):
        current = {(r[1], r[2], r[3]): r[7] for r in active}
        with original.open(newline="") as stream:
            past = {(r["gpu"], int(r["k"]), int(r["rows"])): float(r["strict"])
                    for r in csv.DictReader(stream)}
        overlap = current.keys() & past.keys()
        if overlap:
            assert len(overlap) == 60 * len(files)
            table.append(f"\nOn the {len(overlap)} matching board/shape pairs the original "
                         f"confirmation measured {stat.geometric_mean(past[k] for k in overlap):.3f}x "
                         f"and this check measured {stat.geometric_mean(current[k] for k in overlap):.3f}x strict.")
    return "\n".join(table)


if __name__ == "__main__":
    files = [Path(p) for p in sys.argv[1:]] or sorted(Path(__file__).parent.glob("raw/RTX_*.csv"))
    assert files
    print(report(files))
