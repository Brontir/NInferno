#!/usr/bin/env python3
"""route_table_classes.py: the measured route tables (routes/<class>.json) in the width-class form
the loader reads them in (src/ops/generic/route_table.h width_class_top).

Through T = 64 (the verify widths of one to eight sequences) a speed band answers at the call's own
width; past it one class, 65 up: the route of the band that reaches widest into 65-128, the one at
T = 128 where a band holds it (route_table.cpp speed_band). This tool rewrites each "bands" list as
the loader answers it: the bands through T = 64 as they are (cut at 64), then one band for the
class, adjacent bands of one route merged; the loader answers every width the same before and
after. A claiming entry ("claim") keeps its exact widths, as the loader reads it. evidence_us rows
stay (route_table_prune.py reads them only as the entry's gain). Prefill bands, "prefill" routes,
R8 and MoE bands are not speed bands of the generic path and stay as they are; the predicted
overlays (routes/pick, T 9-32) are exact widths already.

    route_table_classes.py [--check] [FILE ...]   (default: routes/*.json)

--check rewrites nothing and exits 1 when a file is not in the class form (the CI test's form).
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXACT = 64                 # route_table.h kExactMaxTokens
TOPS = (128,)              # route_table.h kWidthClassTops
WIDEST = 1 << 24          # route_tune_tool.cpp: the widest band's t_max


def class_top(t):
    return t if t <= EXACT else TOPS[0]


def class_first(top):
    return EXACT + 1


def lookup(bands, t):
    for b in bands:
        if b[0] <= t <= b[1]:
            return b[2]
    return None


def class_band(bands, t):
    """The loader's band past T = 64 (route_table.cpp speed_band): of the bands reaching into 65-128, the one
    reaching widest in it (T = 128 where a band holds it); where none reaches the class, the band holding t."""
    top = class_top(t)
    first = class_first(top) if t > EXACT else t
    best = None
    for b in bands:
        if b[1] < first or b[0] > top:
            continue
        if best is None or min(b[1], top) > min(best[1], top):
            best = b
    return best[2] if best else lookup(bands, t)


def read(bands, t, claim=False):
    """The route the loader answers at width t: the exact band through T = 64 and for a claim, else the class's."""
    return lookup(bands, t) if t <= EXACT or claim else class_band(bands, t)


def classes(bands):
    """The bands as the loader answers them: through T = 64 per width, then one band for the class."""
    out = []

    def add(lo, hi, route):
        if route is None:
            return
        if out and out[-1][2] == route and out[-1][1] + 1 == lo:
            out[-1][1] = hi
        else:
            out.append([lo, hi, route])

    for t in range(1, EXACT + 1):
        add(t, t, lookup(bands, t))
    reach = [b for b in bands if b[1] >= class_first(TOPS[0]) and b[0] <= TOPS[0]]
    if not reach:
        # No band reaches 65-128: the loader reads the widths past 64 at their own bands (speed_band's
        # fallback), so they stay as they are.
        for lo, hi, route in bands:
            if hi > EXACT:
                add(max(lo, EXACT + 1), hi, route)
        return out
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
