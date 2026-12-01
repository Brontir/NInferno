#!/usr/bin/env python3
"""route_table_classes.py: the measured route tables (routes/<class>.json) in the width-class form
the loader reads them in (src/ops/generic/route_table.h width_class_top).

Past T = 8 a speed-profile call takes the route its table holds at its width class's top: 9-16 at
16, 17-32 at 32, 33-64 at 64, every wider call at 128. A finer band past T = 8 is never read, so
this tool rewrites each "bands" list as the loader answers it: the bands of T 1-8 as they are (cut
at T = 8), then one band a class, holding the route the old bands held at the class's top (none
where no band covered the top), adjacent bands of one route merged. The answer at every width is
the same before and after (the loader reads class tops only). Prefill bands, "prefill" routes,
R8 and MoE bands are not speed bands of the generic path and stay as they are. The predicted
overlays (routes/pick) are tools/route_pick/gen.py's output and keep its bands; the loader reads
them at the class tops too.

    route_table_classes.py [--check] [FILE ...]   (default: routes/*.json)

--check rewrites nothing and exits 1 when a file is not in the class form (the CI test's form).
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOPS = (16, 32, 64, 128)  # route_table.h kWidthClassTops
WIDEST = 1 << 24          # route_tune_tool.cpp: the widest band's t_max


def class_top(t):
    if t <= 8:
        return t
    return next((top for top in TOPS if t <= top), TOPS[-1])


def class_first(top):
    return 9 if top == TOPS[0] else top // 2 + 1


def lookup(bands, t):
    for b in bands:
        if b[0] <= t <= b[1]:
            return b[2]
    return None


def classes(bands):
    """The bands as the loader answers them: T 1-8 per width, then one band a class."""
    out = []

    def add(lo, hi, route):
        if route is None:
            return
        if out and out[-1][2] == route and out[-1][1] + 1 == lo:
            out[-1][1] = hi
        else:
            out.append([lo, hi, route])

    for t in range(1, 9):
        add(t, t, lookup(bands, t))
    for top in TOPS:
        hi = WIDEST if top == TOPS[-1] else top
        add(class_first(top), hi, lookup(bands, top))
    return out


def answers(bands, upto=600):
    return [lookup(bands, class_top(t)) for t in range(1, upto + 1)]


def rewrite(path, check):
    text = Path(path).read_text(encoding="utf-8")
    doc = json.loads(text)
    changed = 0
    for e in doc.get("entries", []):
        if "bands" not in e:
            continue
        old = e["bands"]
        new = classes(old)
        if answers(new) != answers(old):
            sys.exit(f"route_table_classes.py: {path}: the class form answers differently (a bug)")
        if new != old:
            changed += 1
            e["bands"] = new
    if changed and not check:
        # The tables' own layout (route_tune_tool.cpp write_route_table: one-space indent).
        Path(path).write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return changed


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("files", nargs="*")
    args = ap.parse_args()
    files = args.files or sorted(map(str, (ROOT / "routes").glob("*.json")))
    bad = 0
    for f in files:
        n = rewrite(f, args.check)
        if n:
            bad += 1
            print(f"{f}: {n} entries {'not in the class form' if args.check else 'rewritten'}")
    if args.check and bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
