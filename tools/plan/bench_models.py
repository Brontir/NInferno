"""Write tests/fixtures/plan/bench_models.json: the plan facts of every recipe the bench measured.

    python3 tools/plan/bench_models.py --serve BUILD/apps/ninferno-serve [--all] [--check]

The plan_bench_fits test (tests/test_plan_bench_fits.cpp) plans every server start of
docs/performance/data/bench.jsonl offline, from facts kept in the fixture. This tool asks
`ninferno-serve <recipe> --plan --no-load --json` for each recipe's "source_facts" (the facts the
offline plan stands on, read from the hub: the GGUF header and listing, or config.json;
product::plan_facts_json) and stores them under the recipe. Needs the hub (or its cache).

By default it adds the recipes the fixture lacks and keeps the others as they are. --all rewrites
every recipe the bench measured. --check writes nothing: it lists the missing recipes, and the
stored facts that differ from what the build reads now, and exits 1 when anything is missing.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "docs/performance/data/bench.jsonl"
FIXTURE = ROOT / "tests/fixtures/plan/bench_models.json"


def bench_recipes(path: Path) -> list[str]:
    """The recipes of NInferno's server starts in bench.jsonl, as the test selects them."""
    recipes = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row.get("flags"), str) or not isinstance(row.get("value"), (int, float)):
            continue
        if row.get("engine", "ninferno") != "ninferno":
            continue
        recipes.add(row["recipe"])
    return sorted(recipes)


def facts_of(serve: str, recipe: str) -> dict:
    cmd = [serve, *shlex.split(recipe), "--plan", "--no-load", "--json", "--plan-device", "RTX 4090"]
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    except subprocess.TimeoutExpired:
        raise SystemExit(f"{recipe}: no plan in 600 s (the hub?)")
    try:
        doc = json.loads(done.stdout)
    except json.JSONDecodeError:
        raise SystemExit(f"{recipe}: no plan document (rc {done.returncode}): {done.stderr.strip()[-400:]}")
    if "source_facts" not in doc:
        raise SystemExit(f"{recipe}: the plan has no source_facts (a build before plan_facts_json?)")
    # A GGUF repository without --quant plans the board's pick of its listing: facts of one file
    # only when the listing holds one, else they would follow the board (RTX 4090) the tool names.
    # (A recipe with --quant, or a checkpoint, plans one model and lists no quantizations.)
    if " --quant " not in f" {recipe} " and len(doc.get("quants") or []) > 1:
        raise SystemExit(f"{recipe}: a listing of {len(doc['quants'])} quantizations and no --quant")
    return doc["source_facts"]


def write(models: dict) -> None:
    FIXTURE.write_text(json.dumps(models, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--serve", required=True, help="a ninferno-serve build")
    parser.add_argument("--all", action="store_true", help="rewrite every recipe, not only the missing")
    parser.add_argument("--check", action="store_true", help="write nothing; report and exit 1 on a gap")
    args = parser.parse_args()

    models = json.loads(FIXTURE.read_text(encoding="utf-8"))
    recipes = bench_recipes(BENCH)
    missing = [r for r in recipes if r not in models]
    if args.check:
        for recipe in recipes:
            if recipe not in models:
                print(f"missing: {recipe}")
                continue
            now, stored = facts_of(args.serve, recipe), models[recipe]
            moved = sorted(k for k in now if k != "shape" and stored.get(k) != now[k])
            moved += sorted("shape." + k for k in now["shape"] if stored.get("shape", {}).get(k) != now["shape"][k])
            if moved:
                print(f"differs: {recipe}: {', '.join(moved)}")
        return 1 if missing else 0
    for recipe in recipes if args.all else missing:
        models[recipe] = facts_of(args.serve, recipe)
        print(f"{recipe}: {models[recipe]['model_type']}, {models[recipe]['weight_bytes']} bytes", flush=True)
    write(models)
    print(f"{FIXTURE.relative_to(ROOT)}: {len(models)} recipes ({len(missing)} were missing)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
