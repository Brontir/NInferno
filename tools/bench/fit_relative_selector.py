#!/usr/bin/env python3
"""Train the native relative ranking offline from measured, admitted races.

Use gzip JSONL archives of rows with query, arch, fit_kernel_sha256 and times_us (positive
medians), and optionally unstable (routes whose repeated timings disagreed).
Supply --host 86=... --host 89=... --host 120=... for matching host builds.
With --validate the races are scored out of fold instead (a board, or a projection shape, the
fit never saw) beside the engine's evidence choice, and no fit is written.
See docs/maintainer/route-regret.md for the measurement and evaluation protocol.
"""
import argparse
import collections
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

import lightgbm as lgb
import numpy as np
import relative_census
from relative_fit_folds import fold_of, regret_table
from relative_fit_digest import (HISTORICAL_ARCHIVE, feature_identity, fit_menu, fit_scope,
                                 kernel_digest, measurement_identity, scope_lines)


def relevance(times):
    """Integer relevance from regret. Invariant to a common clock/scale error."""
    times = np.asarray(times, dtype=np.float64)
    if times.ndim != 1 or len(times) < 2 or not (np.isfinite(times) & (times > 0)).all():
        raise ValueError("each race needs at least two finite positive medians")
    log_ratio = np.log(np.minimum(times / times.min(), 2.5))
    return np.rint(8 * np.exp(-6 * log_ratio)).astype(np.int32)


def project(host, rows, expected_digest, exporters):
    requests = [dict(r["query"], features_for=sorted(r["times_us"]), relative=True,
                     fit_candidates=True) for r in rows]
    result = subprocess.run(
        [host, "route-analyzer", "--execution", "--launch", "graph"],
        input="".join(json.dumps(q) + "\n" for q in requests),
        text=True, capture_output=True, check=True)
    for row, q, answer in zip(rows, requests, result.stdout.splitlines(), strict=True):
        reply = json.loads(answer)
        measured = row["times_us"]
        eligible = fit_menu(reply, row["arch"], expected_digest)
        exporters.add((row["arch"], feature_identity(reply), reply["fit_kernel_sha256"]))
        names, features, times = [], [], []
        if not eligible or not eligible.issubset(measured):
            raise ValueError(f"incomplete race for {row['query']}")
        # A measured route the inputs do not describe yet stays out of the ranking it cannot
        # enter. The race keeps its time for the fit that learns to describe it. A route
        # whose repeated passes disagreed was raced, and its time teaches nothing.
        unstable = set(row.get("unstable", ()))
        for name, vector in zip(q["features_for"], reply["relative_inputs"], strict=True):
            if name in eligible and name not in unstable and vector is not None:
                names.append(name)
                features.append(vector)
                times.append(measured[name])
        if len(times) < 2:
            continue
        yield row, names, features, times


Race = collections.namedtuple("Race", "arch query names times")


def archive_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def batches(sources, max_tokens=None):
    """Rows of every archive in the order given, in runs of one architecture.

    The frozen first archive is known by its bytes, and only its rows may lack an
    identity.
    """
    seen = set()
    pending = []
    for source in sources:
        historical = archive_digest(source) == HISTORICAL_ARCHIVE
        with gzip.open(source, "rt", encoding="utf-8") as file:
            for line in file:
                row = json.loads(line)
                key = json.dumps(row["query"], sort_keys=True)
                if key in seen:
                    raise ValueError(f"duplicate query {key}")
                seen.add(key)
                if max_tokens and row["query"]["tokens"] > max_tokens:
                    continue
                row["identity"] = measurement_identity(row, historical)
                if pending and (len(pending) >= 128 or pending[0]["arch"] != row["arch"]):
                    yield pending
                    pending = []
                pending.append(row)
    if pending:
        yield pending


def dataset(sources, hosts, expected_digest, max_tokens=None):
    identities, exporters = {}, set()
    features, labels, races, queries = [], [], [], []
    for batch in batches(sources, max_tokens):
        arch = batch[0]["arch"]
        for row in batch:
            identity = row["identity"]
            if identity != identities.setdefault(arch, identity):
                raise ValueError(f"mixed measurement identities for SM{arch}")
            queries.append((arch, row["query"]))
        for row, names, x, times in project(hosts[arch], batch, expected_digest, exporters):
            features.extend(x)
            labels.extend(relevance(times))
            races.append(Race(arch, row["query"], names, np.asarray(times)))
    x = np.asarray(features, dtype=np.float32)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("bad feature matrix")
    if len(exporters) != len(identities):
        raise ValueError("an exporter changed its feature identity during the fit")
    fit = {arch: (identities[arch], features) for arch, features, _ in exporters}
    for arch, _, kernels in sorted(exporters):
        if kernels != identities[arch]:
            print(f"SM{arch}: the races timed earlier kernels, this fit will say a refit is due")
    return x, np.asarray(labels), races, fit, fit_scope(queries)


# A race of a shape the census records from a served model counts this many times: the trees
# are a fixed size, and the calls a server really makes must not lose their own order to the
# many shapes that only spread the geometry. On eight boards the served models' calls lost
# 0.55 % of their time to the best route unweighted and 0.30 % at 4, with a projection shape
# the fit never saw no worse (1.4 %); at 10 the unseen shapes began to pay (1.5 %).
SERVED_WEIGHT = 4
# A race's shape as the census spells it: an absent policy or epilogue is the query's default.
SHAPE_DEFAULTS = tuple(zip(relative_census.SHAPE, (None, "a8", "store", None, None)))


def race_weights(races, census):
    """One weight a race: SERVED_WEIGHT where the census marks its shape served, else 1."""
    return np.asarray([SERVED_WEIGHT if census.get(tuple(race.query.get(name, default)
                                                         for name, default in SHAPE_DEFAULTS))
                       else 1 for race in races], dtype=np.float64)


def train(x, y, groups, weights):
    # Sized on the races of eight boards. 200 trees of 23 leaves lost 3.7 % of the summed time
    # to the best route on a projection shape the fit never saw (--validate shape), these
    # 1.4 %, and on the calls of the served models they hold, 0.3 %. Larger leaves keep a
    # served shape's own order where its neighbours' differs. Neither more leaves nor more
    # trees gained further, and 500 trees of 63 leaves fit the 16-bit node index.
    params = dict(objective="lambdarank", lambdarank_truncation_level=5, learning_rate=.06,
                  num_leaves=63, min_data_in_leaf=8, lambda_l2=.25, max_bin=127, num_threads=6,
                  force_col_wise=True, verbosity=-1, deterministic=True, seed=4837)
    data = lgb.Dataset(x, label=y, group=groups, weight=np.repeat(weights, groups))
    return lgb.train(params, data, num_boost_round=500)


def evidence_choice(hosts, races):
    """The route the engine's evidence policy executes for each race, by the same exporters."""
    chosen = [None] * len(races)
    for arch in sorted({r.arch for r in races}):
        part = [i for i, r in enumerate(races) if r.arch == arch]
        result = subprocess.run(
            [hosts[arch], "route-analyzer", "--execution", "--launch", "graph"],
            input="".join(json.dumps(races[i].query) + "\n" for i in part),
            text=True, capture_output=True, check=True)
        for i, answer in zip(part, result.stdout.splitlines(), strict=True):
            chosen[i] = json.loads(answer).get("executed")
    return chosen


def validate(x, y, races, weights, hosts, by):
    """Score every race with a fit that never saw its fold."""
    sizes = np.asarray([len(r.names) for r in races])
    ends = np.cumsum(sizes)
    folds = np.asarray([fold_of(r.query, by) for r in races])
    if len(set(folds)) < 2:
        raise ValueError(f"--validate {by} needs at least two folds")
    evidence = evidence_choice(hosts, races)
    picks = []
    for fold in sorted(set(folds)):
        inside = np.repeat(folds != fold, sizes)
        model = train(x[inside], y[inside], sizes[folds != fold], weights[folds != fold])
        for i in np.flatnonzero(folds == fold):
            race = races[i]
            scores = model.predict(x[ends[i] - sizes[i]:ends[i]])
            stock = dict(zip(race.names, race.times)).get(evidence[i])
            picks.append((race.arch, race.query["tokens"], race.times.min(),
                          race.times[int(np.argmax(scores))], stock))
    return regret_table(picks)


def margin(model, x, races, percent):
    """The score lead at which a candidate is typically `percent` slower than the first.

    The engine overrules the evidence walk's route only by a wider lead: an isolated race
    orders two kernels inside a round to a few percent, not exactly. Read off the fit's own
    races: every candidate against its race's first by score, in windows of ascending lead,
    the median lead of the first window whose median slowdown reaches the percentage.
    """
    scores = model.predict(x)
    leads, slower = [], []
    end = 0
    for race in races:
        begin, end = end, end + len(race.names)
        s, first = scores[begin:end], int(np.argmax(scores[begin:end]))
        others = np.arange(len(s)) != first
        leads.extend(s[first] - s[others])
        slower.extend(race.times[others] / race.times[first] - 1)
    order = np.argsort(leads, kind="stable")
    leads, slower = np.asarray(leads)[order], np.asarray(slower)[order]
    window = max(501, len(leads) // 400)
    for begin in range(0, len(leads) - window + 1, window // 4):
        if np.median(slower[begin:begin + window]) >= percent / 100:
            return float(np.median(leads[begin:begin + window]))
    raise ValueError(f"no score lead of the fit means {percent} % of time")


def as_float(value):
    v = format(float(np.float32(value)), ".9g")
    return v + ("f" if "." in v or "e" in v else ".0f")


def export(model, archives, inputs, cells, width, lead, max_tokens=None):
    nodes, roots = [], []

    def node(tree):
        index = len(nodes)
        nodes.append(None)
        if "leaf_value" in tree:
            # The selector minimizes. LambdaRank assigns larger scores to faster kernels.
            nodes[index] = (-tree["leaf_value"], 0, -1)
        else:
            if tree["decision_type"] != "<=" or not 0 <= tree["split_feature"] < width:
                raise ValueError("unsupported split")
            t = tree["threshold"]
            split = np.float32(t)
            if float(split) > t:
                split = np.nextafter(split, np.float32(-np.inf))
            node(tree["left_child"])
            right = node(tree["right_child"])
            nodes[index] = (split, right, tree["split_feature"])
        return index

    for tree in model.dump_model()["tree_info"]:
        roots.append(node(tree["tree_structure"]))
    if not roots or len(nodes) > 65535:
        raise ValueError("model exceeds native index range")
    lines = ["// Generated by tools/bench/fit_relative_selector.py. Do not edit.",
             *(f"// Races SHA-256 {digest}" for digest in archives),
             *([f"// Races wider than {max_tokens} tokens left out."] if max_tokens else []),
             "// Build architecture, the kernels the races timed, the feature exporter of the fit.",
             "constexpr FitIdentity kFitIdentities[] = {",
             *(f'    {{{arch}, "{inputs[arch][0]}",\n     "{inputs[arch][1]}"}},'
               for arch in sorted(inputs)),
             "};",
             *scope_lines(cells),
             "// The score lead under which the evidence walk's route stands (see margin()).",
             f"constexpr float kFitMargin = {as_float(lead)};",
             "constexpr std::uint16_t kRoots[] = {"]
    for i in range(0, len(roots), 12):
        lines.append("    " + ", ".join(map(str, roots[i:i + 12])) + ",")
    lines.extend(["};", "constexpr Node kNodes[] = {"])
    lines.extend(f"    {{{as_float(v)}, {right}, {feature}}}," for v, right, feature in nodes)
    lines.append("};")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--races", type=Path, action="append", required=True,
                        help="a race archive; repeat to fit several, in this order")
    parser.add_argument("--host", action="append", required=True, metavar="ARCH=PATH")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--validate", choices=("board", "shape"),
                        help="write the out-of-fold regret table to --out instead of a fit")
    parser.add_argument("--census", type=Path, default=relative_census.CENSUS,
                        help="the shapes recorded from served models weigh SERVED_WEIGHT")
    parser.add_argument("--margin-percent", type=float, default=5,
                        help="the typical time a candidate must lose to the first before the "
                             "ranking overrules the evidence walk's route")
    parser.add_argument("--max-tokens", type=int,
                        help="leave wider races out: the fit serves every width it holds")
    args = parser.parse_args()
    hosts = {int(s): Path(name).resolve() for s, name in (item.split("=", 1) for item in args.host)}
    inputs = kernel_digest()
    archives = [archive_digest(path) for path in args.races]
    if len(set(archives)) != len(archives):
        raise ValueError("a race archive is named twice")
    x, y, races, identities, cells = dataset(args.races, hosts, inputs, args.max_tokens)
    weights = race_weights(races, relative_census.read(args.census))
    if args.validate:
        table = validate(x, y, races, weights, hosts, args.validate)
        lines = ["arch\tband\traces\trelative_regret_pct\tevidence_regret_pct\tevidence_races",
                 *("\t".join(str(v) if not isinstance(v, float) else f"{v:.2f}" for v in row)
                   for row in table)]
        args.out.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
        print(*lines, sep="\n")
        return
    groups = np.asarray([len(r.names) for r in races])
    model = train(x, y, groups, weights)
    if inputs != kernel_digest() or archives != [archive_digest(path) for path in args.races]:
        raise ValueError("kernel inputs or a race archive changed during training")
    args.out.write_text(export(model, archives, identities, cells, x.shape[1],
                               margin(model, x, races, args.margin_percent), args.max_tokens),
                        encoding="utf-8", newline="\n")
    print(f"{len(groups)} races, {len(y)} candidates, {model.num_trees()} trees")


if __name__ == "__main__":
    main()
