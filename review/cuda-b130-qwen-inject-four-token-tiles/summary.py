"""Regenerate all reported numbers from the timing cells."""

from pathlib import Path
import csv
from statistics import median

r = Path(__file__).parent
rows = list(csv.DictReader((r / "cells.csv").open()))


def group(name, f):
    if not f:
        return

    def m(k):
        return median(float(v[k]) for v in f)

    def pct(x):
        return f"{x:+.1f}%"

    a = [float(v["best_pct"]) for v in f]

    def us(k):
        return f"{m(k):.2f}"

    print(
        "|"
        + "|".join(
            [
                name,
                str(len(f)),
                *[us(k) for k in ("before_us", "pair_us", "best_us", "after_us")],
                pct(m("gain_pct")),
                pct(m("best_pct")),
                str(sum(x >= 5 for x in a)),
                pct(min(a)),
            ]
        )
        + "|"
    )


def table():
    print(
        "|Workload|Cells|Stock us|Pair us|Best us|Tile us|vs stock|vs best|>=5% vs best|Min vs best|"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")


def gpu(v):
    return v["gpu"].replace("_", " ")


print("# Separate HC injection\n")
print(
    "Times are medians, in microseconds per graph call. Percentages use paired times. Timings include distinct real banks or matching generated arrays, as labeled. Every cell counts once. The last three columns use the faster control in each mirrored trial pair.\n"
)
for chain in ("0", "1"):
    title = "Standalone" if chain == "0" else "Low-rank SiLU and injection"
    print("### " + title + "\n")
    allrows = [
        v
        for v in rows
        if v["stage"] == "hold" and v["chain"] == chain and "_repeat" not in v["gpu"]
    ]
    active = [v for v in allrows if v["use"] == "1"]
    public = [v for v in active if v["id"] == "2"]
    table()
    group("Public K10240", public)
    for card in sorted(set(map(gpu, public))):
        group(card, [v for v in public if gpu(v) == card])
    group("Long T512+", [v for v in public if int(v["t"]) >= 512])
    for t in (128, 255, 256, 257, 512, 1024, 2048, 4095, 4096):
        group(f"T{t}", [v for v in public if int(v["t"]) == t])
    group("First enabled T", [v for v in public if int(v["t"]) == 2 * int(v["sms"])])
    group(
        "First three tail lengths",
        [v for v in public if 1 <= int(v["t"]) - 2 * int(v["sms"]) <= 3],
    )
    group("Generated K8192", [v for v in active if v["K"] == "8192"])
    group("Generated K12288", [v for v in active if v["K"] == "12288"])
    group("All enabled", active)
    print(
        "\nThe tile beat both controls in",
        sum(int(x["better"]) for x in public),
        "of",
        sum(int(x["cycles"]) for x in public),
        "mirrored pairs with enabled public banks.",
    )
    print("\n#### 4096 columns by GPU\n")
    table()
    for card in sorted(set(map(gpu, public))):
        group(card, [v for v in public if gpu(v) == card and v["t"] == "4096"])
    print("\n#### Forced outside the dispatch\n")
    table()
    for k in ("6144", "10240"):
        group("K" + k, [v for v in allrows if v["use"] == "0" and v["K"] == k])
    print()
print("### First pass on other banks\n")
print(
    "The pilot uses direct graph launches. Short widths are controls. The long groups use K10240 and T >= 512 as in the original forecast.\n"
)
table()
for mode in ("Long", "Short", "Generated"):
    for arm in ("w2", "w4", "w8", "x2", "x4", "r4"):
        group(
            f"{mode} {arm}",
            [
                v
                for v in rows
                if v["stage"] == "cross"
                and v["arm"] == arm
                and mode
                == (
                    "Generated"
                    if v["id"] == "-1"
                    else "Long"
                    if int(v["t"]) >= 512
                    else "Short"
                )
            ],
        )

for card in sorted({v["gpu"] for v in rows if "_repeat" in v["gpu"]}):
    print(
        "\n### Independent repeat on "
        + card.split("_repeat")[0].replace("_", " ")
        + "\n"
    )
    table()
    for chain, label in [("0", "Standalone"), ("1", "SiLU and injection")]:
        runs = [v for v in rows if v["gpu"] == card and v["chain"] == chain]
        active = [v for v in runs if v["use"] == "1"]
        group(label + " public", [v for v in active if v["id"] == "2"])
        for t in ("4095", "4096"):
            group(label + " T" + t, [v for v in active if v["t"] == t])
        group(label + " generated", [v for v in active if v["id"] == "-1"])
        group(label + " forced outside", [v for v in runs if v["use"] == "0"])
