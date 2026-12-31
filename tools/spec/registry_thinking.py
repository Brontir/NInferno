#!/usr/bin/env python3
"""Maintainer tool: put thinking_rounds.py's runs into the drafter registry's records of a model.

    python tools/spec/registry_thinking.py unsloth/Qwen3.5-9B-MTP-GGUF mtp:5=a.jsonl dflash:7=b.jsonl
        ... [--quant LABEL] [--chains part1.json part2.json ...] [--registry PATH]

The thinking section of every record of the repository, or with --quant of that file alone (its lab
boards: drafts are accepted alike on all), then holds what these runs drafted. The time of a round stays the record's own, so the section's
seconds are that time over the runs' rounds. All drafting configurations of a record have to be
given: two configurations are compared over the same texts or not at all. --chains sums the thinking
chains of `spec-tune --out FILE --corpus PART` runs over the same texts.

It prints what each configuration yielded before and now, and the standard error of the ratio of
the drafters over the texts, each at the depth that yields most. Decision 346 asks for about 1 %.
"""
from __future__ import annotations

import argparse
import itertools
import json
import random
import statistics
from pathlib import Path

from registry_add import write_registry

REGISTRY = Path(__file__).resolve().parents[2] / "src/spec/data/drafter_registry.json"


def read_runs(path: Path) -> dict[int, list[int]]:
    """A thinking_rounds.py file by text: tokens decoded, rounds, drafted, accepted."""
    rows = (json.loads(line) for line in path.read_text().splitlines())
    return {index: rest for index, *rest in rows if rest[1] > 0}


def tokens_a_round(rows: list[list[int]]) -> float:
    return sum(r[0] for r in rows) / sum(r[1] for r in rows)


def ratio_error(a: dict[int, list[int]], b: dict[int, list[int]], draws: int = 400) -> float:
    """The standard error, in per cent, of b's tokens a round over a's on their common texts."""
    both = [(a[i], b[i]) for i in a if i in b]
    rng = random.Random(1)
    ratios = []
    for _ in range(draws):
        drawn = rng.choices(both, k=len(both))
        ratios.append(tokens_a_round([y for _, y in drawn]) / tokens_a_round([x for x, _ in drawn]))
    return 100 * statistics.stdev(ratios) / statistics.mean(ratios)


def thinking_of(old: dict, rows: list[list[int]]) -> dict:
    """The record's measurement `old` over these texts, at its own time a round."""
    tokens, rounds, drafted, accepted = (sum(column) for column in zip(*rows))
    share = rounds / old["rounds"]
    seconds = old["seconds"] * share
    new = dict(old, prompts=len(rows), tokens=tokens, rounds=rounds, drafted=drafted,
               accepted=accepted, seconds=seconds, acceptance=accepted / max(1, drafted),
               tok_s=tokens / seconds, tokens_per_round=tokens / rounds)
    for count in ("graph_kernels", "graph_rounds"):
        if count in old:
            new[count] = round(old[count] * share)
    return new


def summed(parts: list[list[dict]]) -> list[dict] | None:
    """The chains of several tunes as one, floor by floor."""
    if not parts:
        return None
    return [{"accepted": sum(cut["accepted"] for cut in cuts), "floor": cuts[0]["floor"],
             "rounds": [sum(column) for column in zip(*(cut["rounds"] for cut in cuts))]}
            for cuts in zip(*parts)]


def update(tune: dict, runs: dict[str, dict[int, list[int]]], chains: list | None) -> None:
    for at, measured in enumerate(tune["measurements"]):
        if measured["family"] != "thinking" or measured["config"] == "plain":
            continue
        config = measured["config"].split("+")[0]
        if config not in runs:
            raise SystemExit(f"no run of {config}, which the record of {tune['key']['gpu']} has")
        new = thinking_of(measured, list(runs[config].values()))
        print(f"  {config:12} {measured['tokens_per_round']:.2f} -> {new['tokens_per_round']:.2f} "
              f"tokens a round, {new['prompts']} texts")
        tune["measurements"][at] = new
    if chains is not None:
        tune.setdefault("chains", {})["thinking"] = chains


def records_of(registry: dict, repository: str, quant: str) -> list[dict]:
    """The records of a repository (or repository@revision), with `quant` that file's alone."""
    named = ((p, *p["target_repo"].partition(" ")[::2]) for p in registry["pairs"])
    return [p for p, repo, label in named
            if repository in (repo, repo.split("@")[0]) and quant in ("", label)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("repository", help="the records' repository, or repository@revision")
    parser.add_argument("--quant", default="", help="only the records of this quantization")
    parser.add_argument("runs", nargs="+", metavar="CONFIG=FILE")
    parser.add_argument("--chains", type=Path, nargs="+", default=[])
    parser.add_argument("--registry", type=Path, default=REGISTRY)
    args = parser.parse_args()
    runs = {config: read_runs(Path(path)) for config, path in (r.split("=", 1) for r in args.runs)}
    chains = summed([json.loads(p.read_text())["chains"]["thinking"] for p in args.chains])
    registry = json.loads(args.registry.read_text(encoding="utf-8"))
    before = json.loads(args.registry.read_text(encoding="utf-8"))
    records = records_of(registry, args.repository, args.quant)
    if not records:
        raise SystemExit(f"no record of {args.repository} {args.quant}")
    for record in records:
        print(record["target_repo"], record["tune"]["key"]["gpu"])
        update(record["tune"], runs, chains)
    # Each drafter at the configuration that yields most, the ones a choice compares.
    best: dict[str, str] = {}
    for config, rows in runs.items():
        mode = config.split(":")[0]
        if mode not in best or (tokens_a_round(list(rows.values()))
                                > tokens_a_round(list(runs[best[mode]].values()))):
            best[mode] = config
    for a, b in itertools.combinations(sorted(best.values()), 2):
        error = ratio_error(runs[a], runs[b])
        print(f"  {b} over {a}: +- {error:.1f} %" + ("  MORE THAN 1 %" if error > 1 else ""))
    write_registry(registry, before, args.registry)


if __name__ == "__main__":
    main()
