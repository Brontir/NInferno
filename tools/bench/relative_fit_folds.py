"""Held-out folds, the regret table and the margin of a relative fit (no training here)."""
import collections
import hashlib
import json
import math
import statistics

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


def model_fold(query, shapes):
    """Where a race stands when the model of `shapes` is held out: "test", "out" or "fit".

    The model's own projections are its test. Every race of one of its geometries (N and K,
    whatever the format, epilogue, width or board) leaves the fit with them: another
    quantization of the same model, or its shapes raced only to spread the geometry, would
    otherwise teach the fit the model it is examined on.
    """
    shape = (query["format"], query.get("policy", "a8"), query.get("epilogue", "store"),
             query["n"], query["k"])
    if shape in shapes:
        return "test"
    return "out" if (query["n"], query["k"]) in {(s[3], s[4]) for s in shapes} else "fit"


def regret_table(picks):
    """Rows (arch, band, races, relative %, evidence %, evidence races) of summed-time regret.

    picks: (arch, tokens, best, relative, evidence or None), the times of one race. Summed
    time weighs a race by its cost, as a served round does. The evidence column sums only
    the races whose evidence route was raced, against their own best. `arch` is the table's
    first key: a model's or a board's name where a validation groups by that.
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


# A held-out board testifies for a band with this many races: fewer are a handful of shapes.
CARRY_RACES = 100
# And it must beat the evidence walk by this much summed time, in percent. The fastest route
# of one pass of a race, scored on its repeat pass, loses 0.05 to 0.06 % to that pass's
# fastest; a comparison of two regrets carries that twice.
CARRY_NOISE = 0.1


def carry_votes(picks):
    """Rows (arch, board, low, high, races, relative %, evidence %) of held-out boards.

    picks: (arch, board, tokens, best, relative, evidence or None) of races scored with
    their board out of the fit: the times of the best route, of the served pick and of the
    evidence walk's route. A row sums one board's races of a width band, and only those that
    timed the evidence route: both regrets are of the same races. `high` is None past BANDS.
    """
    lows = dict(zip((*BANDS, None), (1, *(b + 1 for b in BANDS))))
    cells = collections.defaultdict(lambda: [0, 0.0, 0.0, 0.0])
    for arch, board, tokens, best, relative, evidence in picks:
        if evidence is not None:
            high = next((b for b in BANDS if tokens <= b), None)
            cell = cells[arch, board, lows[high], high]
            for i, value in enumerate((1, best, relative, evidence)):
                cell[i] += value
    return [(*key, c[0], 100 * (c[2] / c[1] - 1), 100 * (c[3] / c[1] - 1))
            for key, c in sorted(cells.items(), key=lambda kv: (kv[0][0], kv[0][2], kv[0][1]))]


def carried_bands(votes, floor=CARRY_RACES, noise=CARRY_NOISE):
    """The widths a fit is carried to boards it has no race of: [(arch, low, high)].

    votes: carry_votes' rows. A band of an architecture is carried where every held-out
    board of it with `floor` races there beat the evidence walk by `noise`, and one did. A
    board held out at either end of its architecture's range is ranked from one side only,
    so the vote of each board is also the measure of carrying past the raced range. The
    measure exists only while another board of the architecture stays in the fit: an
    architecture of one raced board was examined with none of its own, so nothing of it is
    carried.
    """
    boards = collections.defaultdict(set)
    for arch, board, *_ in votes:
        boards[arch].add(board)
    bands = collections.defaultdict(list)
    for arch, _, low, high, races, relative, evidence in votes:
        if races >= floor and len(boards[arch]) > 1:
            bands[arch, low, high].append(relative + noise <= evidence)
    return sorted((key for key, passed in bands.items() if all(passed)),
                  key=lambda key: key[:2])


def race_weight(layers):
    """How many times a race counts in the fit, by its shape's layers in the census.

    The trees are a fixed size, and the calls a server really makes must not lose their own
    order to the many shapes that only spread the geometry: a served shape counts twice,
    and once more for every doubling of the calls a round makes of it. On eight boards the
    calls of five served models, each weighed by its calls a round, lost 0.23 % of their
    time to the best route with every served shape at 4, at 1 + log2(layers) and at
    min(layers, 8) alike, and 0.16 % with this; with their shapes held out of the fit,
    1.5 % (1.8 % unweighted). Over all races alike a held-out shape lost 1.6 % (1.4 % at 4).
    """
    return 2 + math.log2(layers) if layers else 1


def served_pick(scores, families, walk, margin):
    """The candidate the engine serves for a call, by index (relative_selector.cpp decide).

    scores: a candidate's score, higher first; families: its kernel family; walk: the index
    of the evidence walk's route, None where the candidates do not hold it; margin: the
    fit's. The first candidate, unless it changes the walk's family by a lead under the
    margin: then the walk's route stands. A race has no round, so the rule of a round of
    several sequences (the walk's ggml matrix kernel stands) is not part of this pick.
    """
    first = max(range(len(scores)), key=scores.__getitem__)
    if (walk is not None and families[first] != families[walk]
            and scores[first] - scores[walk] < margin):
        return walk
    return first


def margin_pair(scores, times, families, walk):
    """A race's (lead, slower) pair for margin_lead, None where the race holds no margin.

    scores: a candidate's held-out score, higher first; times: its measured time; families:
    its kernel family; walk: the index of the evidence walk's route, None where the race did
    not time it. The engine holds a margin only where the first candidate changes the family.
    """
    if walk is None:
        return None
    first = max(range(len(scores)), key=scores.__getitem__)
    if families[first] == families[walk]:
        return None
    return float(scores[first] - scores[walk]), float(times[walk] / times[first] - 1)


def margin_lead(pairs, percent):
    """The score lead at which the evidence walk's route is typically `percent` slower.

    pairs: (lead, slower) of a race's evidence route against the first candidate by score,
    where the two are kernels of different families: the lead in score units, and the
    route's measured time above the first's as a fraction (negative where the race
    contradicts the order). The engine changes the family only by a wider lead, because an
    isolated race orders the kernels of two families inside a round to a few percent, not
    exactly. Read off in windows of ascending lead: the median lead of the first window
    whose median slowdown reaches the percentage.
    """
    pairs = sorted(pairs)
    window = max(201, len(pairs) // 40)
    for begin in range(0, len(pairs) - window + 1, max(1, window // 4)):
        part = pairs[begin:begin + window]
        if statistics.median(p[1] for p in part) >= percent / 100:
            return statistics.median(p[0] for p in part)
    raise ValueError(f"no score lead of the fit means {percent} % of time")
