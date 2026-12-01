#!/usr/bin/env python3
"""route_table_classes.py: the measured route tables (routes/<class>.json) in the width-class form
the loader reads them in (src/ops/generic/route_table.h width_class_top).

Past T = 8 a speed-profile call takes its width class's route (9-16, 17-32, 33-64, 65 up): the route
of the band that reaches widest into the class, the one at the class's top where a band holds it
(route_table.cpp speed_band). This tool rewrites each "bands" list as the loader answers it: the
bands of T 1-8 as they are (cut at T = 8), then one band a class, adjacent bands of one route
merged; the loader answers every width the same before and after. A claiming entry ("claim") keeps
its exact widths, as the loader reads it (route_tune writes class-form bands: a claim re-tuned keeps
the exact widths its claim was measured at, or it covers whole classes again). evidence_us rows stay: a row past T = 8 at a width
between the class tops may have timed a route the class no longer runs there (route_table_prune.py
reads them only as the entry's gain). Prefill bands, "prefill" routes,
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


def class_band(bands, t):
    """The loader's band past T = 8 (route_table.cpp speed_band): of the bands reaching into t's class, the one
    reaching widest in it (the class's top where a band holds it)."""
    top = class_top(t)
    first = class_first(top) if t > 8 else t
    best = None
    for b in bands:
        if b[1] < first or b[0] > top:
            continue
        if best is None or min(b[1], top) > min(best[1], top):
            best = b
    return best[2] if best else None


def read(bands, t, claim=False):
    """The route the loader answers at width t: the exact band through T = 8 and for a claim, else the class's."""
    return lookup(bands, t) if t <= 8 or claim else class_band(bands, t)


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
        add(class_first(top), hi, class_band(bands, top))
    return out


def answers(bands, upto=600):
    return [read(bands, t) for t in range(1, upto + 1)]


def rewrite(path, check):
    text = Path(path).read_text(encoding="utf-8")
    doc = json.loads(text)
    changed = 0
    for e in doc.get("entries", []):
        # A claim keeps its exact widths (route_table.cpp: past them the shape's own kernel runs).
        if "bands" not in e or e.get("claim"):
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
