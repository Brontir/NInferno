#!/usr/bin/env python3
"""Train the native relative ranking offline from measured, admitted races.

Use one gzip JSONL file with query, arch and times_us (positive medians by route).
Supply --host 86=... --host 89=... --host 120=... for matching host builds.
See docs/maintainer/route-regret.md for the measurement and evaluation protocol.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

import lightgbm as lgb
import numpy as np


def relevance(times):
    """Integer relevance from regret. Invariant to a common clock/scale error."""
    times = np.asarray(times, dtype=np.float64)
    if times.ndim != 1 or len(times) < 2 or not (np.isfinite(times) & (times > 0)).all():
        raise ValueError("each race needs at least two finite positive medians")
    log_ratio = np.log(np.minimum(times / times.min(), 2.5))
    return np.rint(8 * np.exp(-6 * log_ratio)).astype(np.int32)


def project(host, rows):
    requests = [dict(r["query"], features_for=sorted(r["times_us"]), relative=True) for r in rows]
    result = subprocess.run(
        [host, "route-analyzer", "--execution", "--launch", "graph"],
        input="".join(json.dumps(q) + "\n" for q in requests),
        text=True, capture_output=True, check=True)
    for row, q, answer in zip(rows, requests, result.stdout.splitlines(), strict=True):
        reply = json.loads(answer)
        measured = row["times_us"]
        eligible = set(reply["shortlist"])
        features, times = [], []
        if not eligible or not eligible.issubset(measured):
            raise ValueError(f"incomplete race for {row['query']}")
        for name, vector in zip(q["features_for"], reply["relative_inputs"], strict=True):
            if name in eligible:
                if vector is None:
                    raise ValueError("missing inputs for a competing route")
                features.append(vector)
                times.append(measured[name])
        yield features, relevance(times)


def batches(source):
    seen = set()
    with gzip.open(source, "rt", encoding="utf-8") as file:
        pending = []
        for line in file:
            row = json.loads(line)
            key = json.dumps(row["query"], sort_keys=True)
            if key in seen:
                raise ValueError(f"duplicate query {key}")
            seen.add(key)
            if pending and (len(pending) >= 128 or pending[0]["arch"] != row["arch"]):
                yield pending
                pending = []
            pending.append(row)
        if pending:
            yield pending


def dataset(source, hosts):
    features, labels, sizes = [], [], []
    for batch in batches(source):
        for x, y in project(hosts[batch[0]["arch"]], batch):
            features.extend(x)
            labels.extend(y)
            sizes.append(len(x))
    x = np.asarray(features, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != 50 or not np.isfinite(x).all():
        raise ValueError("bad feature matrix")
    return x, np.asarray(labels), np.asarray(sizes)


def train(x, y, groups):
    params = dict(objective="lambdarank", lambdarank_truncation_level=5, learning_rate=.087,
                  num_leaves=23, min_data_in_leaf=26, lambda_l2=.25, max_bin=127, num_threads=6,
                  force_col_wise=True, verbosity=-1, deterministic=True, seed=4837)
    return lgb.train(params, lgb.Dataset(x, label=y, group=groups), num_boost_round=200)


def as_float(value):
    v = format(float(np.float32(value)), ".9g")
    return v + ("f" if "." in v or "e" in v else ".0f")


def kernel_digest():
    root = Path(__file__).resolve().parents[2] / "src/ops/generic"
    files = sorted(path for path in root.rglob("*")
                   if path.suffix in (".cu", ".cuh") or
                   (path.suffix == ".txt" and (root / "data/kernel_facts") in path.parents))
    if not files:
        raise ValueError("no kernel sources")
    manifest = hashlib.sha256()
    for path in files:
        content = path.read_bytes().replace(b"\r\n", b"\n")
        digest = hashlib.sha256(content).hexdigest()
        manifest.update(f"{digest}  {path.relative_to(root).as_posix()}\n".encode())
    return manifest.hexdigest()


def export(model, digest):
    nodes, roots = [], []

    def node(tree):
        index = len(nodes)
        nodes.append(None)
        if "leaf_value" in tree:
            # The selector minimizes. LambdaRank assigns larger scores to faster kernels.
            nodes[index] = (-tree["leaf_value"], 0, -1)
        else:
            if tree["decision_type"] != "<=" or not 0 <= tree["split_feature"] < 50:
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
             f"// Races SHA-256 {digest}",
             f'constexpr char kFitKernels[] = "{kernel_digest()}";',
             "constexpr std::uint16_t kRoots[] = {"]
    for i in range(0, len(roots), 12):
        lines.append("    " + ", ".join(map(str, roots[i:i + 12])) + ",")
    lines.extend(["};", "constexpr Node kNodes[] = {"])
    lines.extend(f"    {{{as_float(v)}, {right}, {feature}}}," for v, right, feature in nodes)
    lines.append("};")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--races", type=Path, required=True)
    parser.add_argument("--host", action="append", required=True, metavar="ARCH=PATH")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    hosts = {int(s): Path(name).resolve() for s, name in (item.split("=", 1) for item in args.host)}
    x, y, groups = dataset(args.races, hosts)
    model = train(x, y, groups)
    digest = hashlib.sha256(args.races.read_bytes()).hexdigest()
    args.out.write_text(export(model, digest), encoding="utf-8", newline="\n")
    print(f"{len(groups)} races, {len(y)} candidates, {model.num_trees()} trees")


if __name__ == "__main__":
    main()
