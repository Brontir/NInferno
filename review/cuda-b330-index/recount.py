"""Recount the confirmation grids in this checkout, using Python 3.10+."""

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean, median

HERE = Path(__file__).resolve().parent


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def heads(root):
    # Eleven randomized pairs. The strict arm uses the faster stock run.
    by_case = defaultdict(list)
    for row in read(root / "results.csv"):
        if row["phase"] != "confirm" or row["primary"] != "1":
            continue
        a, b, c, d = (float(row[key]) for key in
                      ("before_first", "before_second", "after_first", "after_second"))
        key = tuple(row[k] for k in ("gpu", "case", "candidate", "seed"))
        by_case[key].append(((a + b) / (c + d), 2 * min(a, b) / (c + d)))
    for key, values in by_case.items():
        if len(values) != 11:
            raise ValueError(f"{key} has {len(values)} pairs")
        yield tuple(map(median, zip(*values)))


def routed(number, row):
    name = row["work"]
    if number == 2904:
        return 32 <= int(name.rsplit("m", 1)[1]) <= 256
    if number == 2914:
        slots = int(name.removeprefix("slots").split("p", 1)[0])
        return slots > 256 and 0 < int(row["rows"]) <= 16
    if number == 2918:
        return int(row["rows"]) > 128
    return number == 2913 or name.startswith("active")


def attention(tag, width, batch, heads, arg, kind):
    # Domain predicates fixed in the individual replay kits.
    return {
        "v2f": width > 16 and arg <= 16,
        "v21g": width * batch >= 6 * heads and arg <= 4096,
        "v24g": bool(arg),
        "v26f": arg >= 512 and kind != 3,
        "v35g": 8192 < width <= 16384 and arg >= 2048,
        "v40f": bool(arg),
        "v43f": width >= 129,
        "v44f": bool(arg),
        "v47f": kind != 2,
        "v65f": True,
        "v75f": arg == 8,
    }[tag]


def series(path):
    blocks = defaultdict(list)
    index = defaultdict(int)
    for row in read(path):
        shape = tuple(int(row[k]) for k in ("width", "batch", "heads", "arg", "kind"))
        key = (row["tag"], *shape)
        if not attention(*key):
            continue
        if int(row["sample"]) == 0:
            index[key] += 1
        a, b, c, d = (float(row[k]) for k in ("a1_us", "a2_us", "b1_us", "b2_us"))
        blocks[key, index[key]].append((a + b) / (c + d))
    for block in blocks.values():
        yield median(block), None


def cases(number, root):
    if (root / "results.csv").is_file():
        yield from heads(root)
    elif (root / "confirm/cells.csv").is_file():
        for row in read(root / "confirm/cells.csv"):
            if routed(number, row):
                ratio = float(row["paired"])
                yield ratio, min(ratio, float(row["best_us"]) / float(row["new_us"]))
    elif (root / "cells.csv").is_file():
        for row in read(root / "cells.csv"):
            if row["included"] == "1":
                yield float(row["ratio"]), None
    else:
        for path in sorted(root.glob("confirm*RTX*.csv")):
            yield from series(path)


def recount(item):
    root = HERE.parent / ("cuda-b330-" + item["slug"])
    pairs = list(cases(item["pr"], root))
    if not pairs:
        raise ValueError(f"No confirmation data in {root}")
    paired, conservative = zip(*pairs)
    has_strict = item["strict"] is not None
    selected = conservative if has_strict else paired
    if any((v is not None) != has_strict for v in conservative):
        raise ValueError(f"Inconsistent strict metric in {root}")
    if not all(math.isfinite(v) and v > 0 for v in (*paired, *selected)):
        raise ValueError(f"Invalid observation in {root}")
    numbers = dict(n=len(selected), w=sum(v >= 1.05 for v in selected),
                   loss=sum(v < 1 for v in selected), worst=min(selected),
                   r=geometric_mean(paired))
    if has_strict:
        numbers["strict"] = geometric_mean(selected)
    for key, value in numbers.items():
        # Some source PR tables round ratios to three decimal places.
        tol = 0 if isinstance(value, int) else 0.000501
        if abs(item[key] - value) > tol:
            raise ValueError((item["pr"], key, item[key], value))
    return numbers


def main():
    items = json.loads((HERE / "metrics.json").read_text(encoding="utf-8"))
    if len(items) != 50 or len({i["pr"] for i in items}) != 50:
        raise ValueError("Expected 50 distinct performance drafts")
    rows = [recount(item) for item in items]
    print(f"Verified {len(rows)} PRs. Median paired speedup {median(r['r'] for r in rows):.3f}x")
    print(f"Primary observations {sum(r['n'] for r in rows)}")
    print(f"At least 1.05x {sum(r['w'] for r in rows)}")
    print(f"Below 1x {sum(r['loss'] for r in rows)}")


if __name__ == "__main__":
    main()
