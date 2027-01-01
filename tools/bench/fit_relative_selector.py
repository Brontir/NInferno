#!/usr/bin/env python3
"""Train the native relative ranking offline from measured, admitted races.

Use gzip JSONL archives of rows with query, arch, fit_kernel_sha256 and times_us (positive
medians), and optionally unstable (routes whose repeated timings disagreed). An archive
given with --rounds holds calls timed as a round runs them (route_race.py --round): its
times replace those of the --races ones, and a call of its own is one more race.
Neither input accepts diagnostic rows measured with --round-before-bytes.
An archive given with --earlier (--earlier-rounds for round times) was raced on earlier
kernels: it fills in the calls no --races or --rounds archive holds, and the fit keeps the
identity of the others.
Supply --host 86=... --host 89=... --host 120=... for matching host builds.
The margin of the fit is read off races scored with their projection shape held out, and
the widths it is carried to a board without races off races scored with their board held
out, so a fit trains once a fold of each beside the stored one.
With --validate the races are scored out of fold instead (a board, a projection shape, or a
served model of the census with every race of its geometries, the fit never saw): the pick
the engine would serve, beside its evidence choice, and no fit is written. With --test the
fit of --races scores the boards of another archive that none of them holds.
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
from relative_fit_folds import (as_in_a_round, carried_bands, carry_votes, fold_of, margin_lead,
                                margin_pair, model_fold, race_weight, regret_table, served_pick,
                                shape_of, time_weight)
from relative_fit_digest import (HISTORICAL_ARCHIVE, board_lines, feature_identity, fit_menu,
                                 fit_scope, input_digest, input_requests, input_sample,
                                 kernel_digest, limit_lines, measurement_identity, race_limits,
                                 scope_lines, within)


def relevance(times):
    """Integer relevance from regret. Invariant to a common clock/scale error."""
    times = np.asarray(times, dtype=np.float64)
    if times.ndim != 1 or len(times) < 2 or not (np.isfinite(times) & (times > 0)).all():
        raise ValueError("each race needs at least two finite positive medians")
    log_ratio = np.log(np.minimum(times / times.min(), 2.5))
    return np.rint(8 * np.exp(-6 * log_ratio)).astype(np.int32)


def project(host, rows, expected_digest, exporters, kept, complete=True):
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
        names, features, times, families = [], [], [], []
        # A call another authority keeps by a summation contract (a wide NVFP4 A16 one) has
        # no menu to rank. An archive raced before that was said may still hold it.
        if not eligible and reply.get("relative_abstain") == "profile":
            kept.append(row["query"])
            continue
        if not eligible or (complete and
                            not eligible.issubset(measured.keys() | set(reply["fit_undescribed"]))):
            raise ValueError(f"incomplete race for {row['query']}")
        # A measured route the inputs do not describe yet stays out of the ranking it cannot
        # enter. The race keeps its time for the fit that learns to describe it. A route
        # whose repeated passes disagreed was raced, and its time teaches nothing.
        unstable = set(row.get("unstable", ()))
        for name, vector, family in zip(q["features_for"], reply["relative_inputs"],
                                        reply["relative_families"], strict=True):
            if name in eligible and name not in unstable and vector is not None:
                names.append(name)
                features.append(vector)
                times.append(measured[name])
                families.append(family)
        if len(times) < 2:
            continue
        # The board as the trees read it, and its name for the reader of the fit.
        yield (row, names, features, times, families,
               (tuple(reply["relative_board"]), f"{reply['chip']}:{reply['sms']}"))


Race = collections.namedtuple("Race", "arch query names times families board")


def archive_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fit_row(source, line):
    row = json.loads(line)
    # Check before a query can replace ordinary timings. Zero is also an explicit override.
    if "round_before_bytes" in row:
        raise ValueError(f"{source}: diagnostic row with round_before_bytes cannot enter the fit")
    return row


def round_rows(sources):
    """The calls timed as a round runs them, by query."""
    rows = {}
    for source in sources:
        with gzip.open(source, "rt", encoding="utf-8") as file:
            for line in file:
                row = fit_row(source, line)
                if row.get("protocol") != "round":
                    raise ValueError(f"{source}: a row timed otherwise than as in a round")
                if rows.setdefault(json.dumps(row["query"], sort_keys=True), row) is not row:
                    raise ValueError(f"duplicate query {row['query']}")
    return rows


def batches(sources, limits, rounds=None):
    """Rows of every archive in the order given, in runs of one architecture.

    The frozen first archive is known by its bytes, and only its rows may lack an
    identity. A row that `rounds` holds takes the times there, and what no archive holds of
    `rounds` follows: races of their own, of the whole menu like any other (project).
    limits: the widths the fit takes (relative_fit_digest.race_limits).
    """
    rounds, formats = dict(rounds or {}), {None}
    pending = []
    for row in rows_of(sources, rounds):
        formats.add(row["query"]["format"])
        if not within(limits, row["query"]):
            continue
        if pending and (len(pending) >= 128 or pending[0]["arch"] != row["arch"]):
            yield pending
            pending = []
        pending.append(row)
    if pending:
        yield pending
    if unknown := limits.keys() - formats:
        raise ValueError(f"--max-tokens names a format without races: {', '.join(unknown)}")


def rows_of(sources, rounds):
    seen = set()
    for source in sources:
        historical = archive_digest(source) == HISTORICAL_ARCHIVE
        with gzip.open(source, "rt", encoding="utf-8") as file:
            for line in file:
                row = fit_row(source, line)
                key = json.dumps(row["query"], sort_keys=True)
                if key in seen:
                    raise ValueError(f"duplicate query {key}")
                seen.add(key)
                row["identity"] = measurement_identity(row, historical)
                if timed := rounds.pop(key, None):
                    if measurement_identity(timed) != row["identity"]:
                        raise ValueError(f"other kernels timed as in a round: {key}")
                    row = as_in_a_round(row, timed)
                yield row
    for row in rounds.values():
        yield dict(row, identity=measurement_identity(row))


def earlier_batches(sources, rounds, held, archs):
    """The rows of earlier kernels' archives that fill in what the fit's own do not hold.

    held: the calls of the fit's own races, by query; archs: the architectures these are of.
    A kernel that changed since keeps the time it had, which its other routes were raced
    beside: the calls of a changed family belong among the fit's own races. An architecture
    without any is refused, for the fit would have no kernels to name for it.
    """
    for batch in batches(sources, {}, rounds):
        if batch[0]["arch"] not in archs:
            raise ValueError(f"--earlier holds SM{batch[0]['arch']}, --races none of it")
        if batch := [r for r in batch if json.dumps(r["query"], sort_keys=True) not in held]:
            yield batch


def dataset(sources, hosts, expected_digest, limits, rounds=None, earlier=(), earlier_rounds=None):
    identities, exporters = {}, set()
    features, labels, races, kept = [], [], [], []

    def take(batch, complete):
        arch = batch[0]["arch"]
        for row, names, x, times, families, board in project(
                hosts[arch], batch, expected_digest, exporters, kept, complete):
            features.extend(x)
            labels.extend(relevance(times))
            races.append(Race(arch, row["query"], names, np.asarray(times), families, board))

    held = set()
    for batch in batches(sources, limits, rounds):
        arch = batch[0]["arch"]
        for row in batch:
            identity = row["identity"]
            if identity != identities.setdefault(arch, identity):
                raise ValueError(f"mixed measurement identities for SM{arch}")
            held.add(json.dumps(row["query"], sort_keys=True))
        take(batch, True)
    own = len(races)
    if earlier:
        for batch in earlier_batches(earlier, earlier_rounds, held, identities.keys()):
            # Raced before today's menu: a route it lacks has no time there (test_boards).
            if batch := [r for r in batch if within(limits, r["query"])]:
                take(batch, False)
        print(f"{own} races of these kernels, {len(races) - own} of earlier ones")
    x = np.asarray(features, dtype=np.float32)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("bad feature matrix")
    if len(exporters) != len(identities):
        raise ValueError("an exporter changed its feature identity during the fit")
    fit = {arch: (identities[arch], features) for arch, features, _ in exporters}
    for arch, _, kernels in sorted(exporters):
        if kernels != identities[arch]:
            print(f"SM{arch}: the races timed earlier kernels, this fit will say a refit is due")
    if kept:
        print(f"{len(kept)} races left out: calls a summation contract keeps from the ranking")
    # The scope is what the fit ranks: a race that entered no ranking widens no cell.
    return x, np.asarray(labels), races, fit, fit_scope((r.arch, r.query) for r in races)


def race_weights(races, census):
    """One weight a race: its layers in the census by its time (race_weight, time_weight)."""
    return np.asarray([race_weight(relative_census.layers(census, race.query))
                       * time_weight(race.times.min()) for race in races], dtype=np.float64)


def train(x, y, groups, weights):
    # Sized on the races of eight boards: 200 trees of 23 leaves lost 3.7 % of the summed time
    # to the best route on a projection shape the fit never saw (--validate shape), these
    # 1.4 %. On the stored fit's ten boards they lose 2.0 %, and 0.5 % on the served shapes
    # the fit holds. Leaves of eight candidates keep a served shape's own order where its
    # neighbours' differs. Neither more leaves nor more trees gained further, and 500 trees of
    # 63 leaves fit the 16-bit node index.
    params = dict(objective="lambdarank", lambdarank_truncation_level=5, learning_rate=.06,
                  num_leaves=63, min_data_in_leaf=8, lambda_l2=.25, max_bin=127, num_threads=6,
                  force_col_wise=True, verbosity=-1, deterministic=True, seed=4837)
    data = lgb.Dataset(x, label=y, group=groups, weight=np.repeat(weights, groups))
    return lgb.train(params, data, num_boost_round=500)


def predictions(model, parts):
    """The scores of every race, given the inputs of each. One pass over all of them: LightGBM
    starts its threads at every call, which costs a race's few rows far more than the trees."""
    cuts = np.cumsum([len(part) for part in parts])[:-1]
    return np.split(model.predict(np.concatenate(parts)), cuts)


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


def held_out(x, y, races, weights, hosts, by):
    """[(race, scores, walk)]: every race scored by a fit that never saw its fold.

    walk is the index of the route the engine's evidence walk executes for the race's call,
    None where the race did not time it.
    """
    sizes = np.asarray([len(r.names) for r in races])
    ends = np.cumsum(sizes)
    folds = np.asarray([fold_of(r.query, by) for r in races])
    if len(set(folds)) < 2:
        raise ValueError(f"held-out {by} scores need at least two folds")
    evidence = evidence_choice(hosts, races)
    scored = []
    for fold in sorted(set(folds)):
        inside = np.repeat(folds != fold, sizes)
        model = train(x[inside], y[inside], sizes[folds != fold], weights[folds != fold])
        held = np.flatnonzero(folds == fold)
        scores = predictions(model, [x[ends[i] - sizes[i]:ends[i]] for i in held])
        scored += [(races[i], given, walk_of(races[i], evidence[i]))
                   for i, given in zip(held, scores, strict=True)]
    return scored


def walk_of(race, route):
    """The index of the evidence walk's route among the race's candidates, None if not raced."""
    return race.names.index(route) if route in race.names else None


def held_out_models(x, y, races, weights, hosts, models):
    """{model: [(race, scores, walk)]}: its projections scored without its geometries.

    models: {model: {its served shape: layers}} (relative_census.members). A model leaves
    the fit with every race of one of its geometries (relative_fit_folds.model_fold).
    """
    if not models:
        raise ValueError("--validate model needs a census that names the models of its shapes")
    sizes = np.asarray([len(r.names) for r in races])
    ends = np.cumsum(sizes)
    evidence = evidence_choice(hosts, races)
    scored = {}
    for name, shapes in sorted(models.items()):
        folds = np.asarray([model_fold(r.query, shapes) for r in races])
        inside = folds == "fit"
        if not inside.any() or not (folds == "test").any():
            raise ValueError(f"--validate model: no races to fit or to test for {name}")
        rows = np.repeat(inside, sizes)
        model = train(x[rows], y[rows], sizes[inside], weights[inside])
        held = np.flatnonzero(folds == "test")
        scores = predictions(model, [x[ends[i] - sizes[i]:ends[i]] for i in held])
        scored[name] = [(races[i], given, walk_of(races[i], evidence[i]))
                        for i, given in zip(held, scores, strict=True)]
    return scored


def unseen_boards(path, races):
    """The rows of an archive whose board no race of the fit is of, one median a route."""
    seen = {race.query["pci_id"] for race in races}
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            if row["query"]["pci_id"] not in seen:
                row["times_us"] = {name: float(np.median(times))
                                   for name, times in row["times_us"].items()}
                rows.append(row)
    if not rows:
        raise ValueError(f"{path} holds no board the fit has not seen")
    return rows


def test_boards(model, rows, hosts, expected_digest):
    """[(race, scores, walk)] of an archive's unseen boards under the fit.

    Such rows were raced by an earlier build, so a route this build admits may be missing:
    the fit then ranks the routes both raced and admitted.
    """
    races, features = [], []
    for arch in sorted({row["arch"] for row in rows}):
        part = [row for row in rows if row["arch"] == arch]
        for begin in range(0, len(part), 128):
            for row, names, x, times, families, board in project(
                    hosts[arch], part[begin:begin + 128], expected_digest, set(), [],
                    complete=False):
                races.append(Race(arch, row["query"], names, np.asarray(times), families, board))
                features.append(np.asarray(x, dtype=np.float32))
    evidence = evidence_choice(hosts, races)
    return [(race, scores, walk_of(race, route)) for race, scores, route in
            zip(races, predictions(model, features), evidence, strict=True)]


def write_table(path, key, table):
    lines = [f"{key}\tband\traces\trelative_regret_pct\tevidence_regret_pct\tevidence_races",
             *("\t".join(str(v) if not isinstance(v, float) else f"{v:.2f}" for v in row)
               for row in table)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(*lines, sep="\n")


def margin(scored, percent):
    """The fit's margin: relative_fit_folds.margin_lead over the races' family changes.

    A pair is a held-out race whose first candidate is a kernel of another family than the
    evidence walk's route: the only choice the engine holds a margin on, scored as the
    engine scores a call it was not fitted on. One margin serves every architecture; each
    one's own reading is printed beside it.
    """
    pairs = [(race.arch, pair) for race, scores, walk in scored
             if (pair := margin_pair(scores, race.times, race.families, walk))]
    lead = margin_lead([pair for _, pair in pairs], percent)
    print(f"margin {lead:.3f} from {len(pairs)} family changes of {len(scored)} races")
    for arch in sorted({arch for arch, _ in pairs}):
        own = [pair for a, pair in pairs if a == arch]
        try:
            print(f"  SM{arch}: {len(own)} pairs, {margin_lead(own, percent):.3f} alone")
        except ValueError:
            print(f"  SM{arch}: {len(own)} pairs, no reading alone")
    return lead


def validate(scored, lead, keys=None, calls=None):
    """The regret table of held-out races under the engine's served pick.

    keys: the table's first key of each race, its architecture where none is given.
    calls: how many times a round makes each race's call, once where none is given. A race of
    a call no round makes is left out.
    """
    keys = keys or [race.arch for race, _, _ in scored]
    calls = calls or [1] * len(scored)
    return regret_table(
        (key, race.query["tokens"], n * race.times.min(),
         n * race.times[served_pick(scores, race.families, walk, lead)],
         None if walk is None else n * race.times[walk])
        for key, n, (race, scores, walk) in zip(keys, calls, scored, strict=True) if n)


def carry(scored, lead):
    """The fit's boards and the widths it is carried past them (carried_bands).

    scored: the races held out a board at a time. Returns ({(arch, inputs): name}, rows).
    """
    boards = {(race.arch, race.board[0]): race.board[1] for race, _, _ in scored}
    votes = carry_votes(
        (race.arch, race.board[0], race.query["tokens"], shape_of(race.query), race.times.min(),
         race.times[served_pick(scores, race.families, walk, lead)],
         None if walk is None else race.times[walk])
        for race, scores, walk in scored)
    carried = carried_bands(votes)

    def widths(low, high):
        return f"{low}-{high}" if high else f"{low}+"

    for arch, inputs, low, high, races, relative, evidence, error in votes:
        print(f"  SM{arch} {boards[arch, inputs]:>10} {widths(low, high):>5}: {races} races, "
              f"{relative:.2f} % against {evidence:.2f} % ({relative - evidence:+.2f} "
              f"+- {error:.2f})")
    for arch in sorted({arch for arch, _ in boards}):
        bands = ", ".join(widths(low, high) for a, low, high in carried if a == arch)
        print(f"SM{arch}: {sum(a == arch for a, _ in boards)} boards, carried to another at "
              f"{bands or 'no width'}")
    return boards, carried


def as_float(value):
    v = format(float(np.float32(value)), ".9g")
    return v + ("f" if "." in v or "e" in v else ".0f")


def input_lines(archives, hosts):
    """The header lines that name the inputs of the fit, an architecture each."""
    lines = []
    for arch, sample in sorted(input_sample(archives).items()):
        reply = subprocess.run([hosts[arch], "route-analyzer", "--execution", "--launch", "graph"],
                               input="".join(json.dumps(q) + "\n" for q in input_requests(sample)),
                               text=True, capture_output=True, check=True)
        answers = [json.loads(line) for line in reply.stdout.splitlines()]
        lines.append(f"// Inputs of SM{arch} SHA-256 {input_digest(sample, answers)}")
    return lines


def export(model, archives, earlier, read, inputs, cells, boards, carried, width, lead, limits):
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
             *(f"// Races of earlier kernels SHA-256 {digest}" for digest in earlier),
             *limit_lines(limits),
             *read,
             "// Build architecture, the kernels the races timed, the feature exporter of the fit.",
             "constexpr FitIdentity kFitIdentities[] = {",
             *(f'    {{{arch}, "{inputs[arch][0]}",\n     "{inputs[arch][1]}"}},'
               for arch in sorted(inputs)),
             "};",
             *scope_lines(cells),
             *board_lines(boards, carried),
             "// The score lead under which an evidence walk's route of another kernel family",
             "// than the first candidate stands (see margin()).",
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
    parser.add_argument("--rounds", type=Path, action="append", default=[],
                        help="an archive of calls timed as a round runs them, whose times "
                             "replace those of --races; repeat for several")
    parser.add_argument("--earlier", type=Path, action="append", default=[],
                        help="an archive raced on earlier kernels, for the calls that none of "
                             "--races and --rounds holds; repeat for several")
    parser.add_argument("--earlier-rounds", type=Path, action="append", default=[],
                        help="the round times of the --earlier archives")
    parser.add_argument("--host", action="append", required=True, metavar="ARCH=PATH")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--validate", choices=("board", "shape", "model"),
                        help="write the out-of-fold regret table to --out instead of a fit")
    parser.add_argument("--test", type=Path,
                        help="write to --out, instead of a fit, the regret table of this "
                             "archive's boards that no --races archive holds")
    parser.add_argument("--census", type=Path, default=relative_census.CENSUS,
                        help="a race weighs by its shape's layers in served models")
    parser.add_argument("--margin-percent", type=float, default=5,
                        help="the typical time the evidence walk's route must lose to a first "
                             "candidate of another kernel family before the ranking changes "
                             "the family")
    parser.add_argument("--max-tokens", action="append", default=[], metavar="[FORMAT=]N",
                        help="leave wider races out, of one format or of all: the fit serves "
                             "every width it holds")
    args = parser.parse_args()
    hosts = {int(s): Path(name).resolve() for s, name in (item.split("=", 1) for item in args.host)}
    inputs = kernel_digest()
    if args.earlier_rounds and not args.earlier:
        raise ValueError("--earlier-rounds without --earlier")
    sources = [*args.races, *args.rounds, *args.earlier, *args.earlier_rounds]
    archives = [archive_digest(path) for path in sources]
    if len(set(archives)) != len(archives):
        raise ValueError("a race archive is named twice")
    limits = race_limits(args.max_tokens)
    x, y, races, identities, cells = dataset(args.races, hosts, inputs, limits,
                                             round_rows(args.rounds), args.earlier,
                                             round_rows(args.earlier_rounds))
    weights = race_weights(races, relative_census.read(args.census))
    if args.validate and args.test:
        raise ValueError("--validate and --test write one table each: give one")
    if args.validate == "model":
        models = relative_census.members(args.census)
        for name, shapes in sorted(models.items()):
            if not any(isinstance(calls, dict) for calls in shapes.values()):
                print(f"{name}: no widths in the census, its rounds count every width alike")
        by_model = held_out_models(x, y, races, weights, hosts, models)
        scored = [row for rows in by_model.values() for row in rows]
        # A model's round makes a call once a layer of its shape: the table sums its time so.
        write_table(args.out, "model", validate(
            scored, margin(scored, args.margin_percent),
            [name for name, rows in by_model.items() for _ in rows],
            [relative_census.round_calls(models[name], race.query)
             for name, rows in by_model.items() for race, _, _ in rows]))
        return
    if args.validate:
        scored = held_out(x, y, races, weights, hosts, args.validate)
        write_table(args.out, "arch", validate(scored, margin(scored, args.margin_percent)))
        return
    groups = np.asarray([len(r.names) for r in races])
    model = train(x, y, groups, weights)
    if args.test:
        lead = margin(held_out(x, y, races, weights, hosts, "shape"), args.margin_percent)
        scored = test_boards(model, unseen_boards(args.test, races), hosts, inputs)
        write_table(args.out, "board", validate(
            scored, lead, [f"{race.query['pci_id']:#06x}" for race, _, _ in scored]))
        return
    if inputs != kernel_digest() or archives != [archive_digest(path) for path in sources]:
        raise ValueError("kernel inputs or a race archive changed during training")
    lead = margin(held_out(x, y, races, weights, hosts, "shape"), args.margin_percent)
    boards, carried = carry(held_out(x, y, races, weights, hosts, "board"), lead)
    own = len(args.races) + len(args.rounds)
    args.out.write_text(export(model, archives[:own], archives[own:],
                               input_lines(args.races, hosts), identities, cells, boards,
                               carried, x.shape[1], lead, limits),
                        encoding="utf-8", newline="\n")
    print(f"{len(groups)} races, {len(y)} candidates, {model.num_trees()} trees")


if __name__ == "__main__":
    main()
