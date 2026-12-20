"""Held-out folds and the regret table of a relative fit's validation (no training here)."""
import collections
import hashlib
import json

BANDS = (4, 8, 16, 32)
SHAPE_FOLDS = 5


def band(tokens):
    low = 1
    for high in BANDS:
        if tokens <= high:
            return f"{low}-{high}"
        low = high + 1
    return f"{low}+"


def fold_of(query, by):
    """The held-out unit of a race: its board, or one of SHAPE_FOLDS groups of shapes.

    A shape is the projection without its width and its board, so every width of a
    projection on every board leaves the fit together.
    """
    if by == "board":
        return query["pci_id"]
    shape = json.dumps([query["format"], query.get("epilogue"), query["n"], query["k"]])
    return int(hashlib.sha256(shape.encode()).hexdigest(), 16) % SHAPE_FOLDS


def regret_table(picks):
    """Rows (arch, band, races, relative %, evidence %, evidence races) of summed-time regret.

    picks: (arch, tokens, best, relative, evidence or None), the times of one race. Summed
    time weighs a race by its cost, as a served round does. The evidence column sums only
    the races whose evidence route was raced, against their own best.
    """
    cells = collections.defaultdict(lambda: [0, 0.0, 0.0, 0, 0.0, 0.0])
    for arch, tokens, best, relative, evidence in picks:
        for key in ((arch, band(tokens)), (arch, "all"), ("all", band(tokens)), ("all", "all")):
            c = cells[key]
            c[0] += 1
            c[1] += best
            c[2] += relative
            if evidence is not None:
                c[3] += 1
                c[4] += best
                c[5] += evidence
    order = [*(band(t) for t in BANDS), band(BANDS[-1] + 1), "all"]
    return [(arch, name, c[0], 100 * (c[2] / c[1] - 1),
             100 * (c[5] / c[4] - 1) if c[3] else None, c[3])
            for (arch, name), c in sorted(cells.items(),
                                          key=lambda kv: (str(kv[0][0]), order.index(kv[0][1])))]
