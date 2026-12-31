"""Compare both planner commits to master in every measured confirmation graph."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median
import sys

base = Path(__file__).resolve().parent
output = csv.writer(sys.stdout, lineterminator="\n")
output.writerow(("gpu", "mode", "assignments", "experts", "slots", "planes", "id",
                 "calls", "misses", "misses_per_call", "master_us", "placement_us", "stack_us",
                 "master_minus_stack_us", "paired_master_over_stack", "paired_placement_over_stack"))
for f in sorted(base.glob("raw/*/*/confirm/run.csv")):
    graphs = defaultdict(lambda: defaultdict(dict))
    with f.open(newline="") as src:
        for x in csv.DictReader(src):
            key = tuple(int(x[k]) for k in ("mode","A","E","S","P","key","n","misses"))
            trial = graphs[key][int(x["sample"])]
            assert x["arm"] not in trial
            trial[x["arm"]] = (float(x["us0"]) + float(x["us1"])) / 2
    assert len(graphs) == 105
    for key, samples in sorted(graphs.items()):
        assert len(samples) == 11 and all(set(t)==set("ABV") for t in samples.values())
        a, b, v = (median(t[k] for t in samples.values()) for k in "ABV")
        ratio_a, ratio_b = (median(t[k]/t["V"] for t in samples.values()) for k in "AB")
        values = (key[-1]/key[-2], a, b, v, a-v, ratio_a, ratio_b)
        output.writerow((f.parents[1].name, *key, *(f"{value:.7f}" for value in values)))
