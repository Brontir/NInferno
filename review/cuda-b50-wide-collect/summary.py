from pathlib import Path
import csv
from statistics import median

root = Path(__file__).parent
rows = list(csv.DictReader((root / "cells.csv").open()))


def group(phase, arm="split", gpu=None):
    return [
        v
        for v in rows
        if v["phase"] == phase and v["arm"] == arm and (not gpu or v["gpu"] == gpu)
    ]


def gain(v):
    return float(v["paired_gain_pct"])


def fmt(gpu):
    return gpu.replace("_", " ")


gpus = sorted({x["gpu"] for x in rows})


def describe(vs):
    if not vs:
        return ""
    values = [gain(v) for v in vs]
    return (
        f"{len(vs)} | {median(float(v['stock_us']) for v in vs):.3f} | {median(float(v['arm_us']) for v in vs):.3f} | "
        f"{median(values):+.2f}% | {min(values):+.2f}% | {max(values):+.2f}% | {sum(g >= 5 for g in values)} | {sum(g < 0 for g in values)}"
    )


def heading():
    print(
        "| Population | Cells | Stock us | Arm us | Gain | Worst | Best | >=5% | Losses |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")


def display(label, vs):
    if vs:
        print("| " + label + " | " + describe(vs) + " |")


if __name__ == "__main__":
    print("# WideMma final collector")
    print()
    print(
        "Rows give the median of each cell's absolute times and paired gains. One cell is a GPU, weight, operation and width. A loss is any negative paired gain. See cells.csv for the individual times, raw launch sizes and wins per turn."
    )
    for phase, title in [
        ("collector", "Isolated collector after an actual projection"),
        ("projection", "Whole projection with rotating weight addresses"),
        ("4096", "4096-token graph, four 1024-token passes"),
        ("8192", "8192-token graph, eight 1024-token passes"),
    ]:
        print(f"\n## {title}\n")
        heading()
        for gpu in gpus:
            display(fmt(gpu), group(phase, gpu=gpu))
        vs = group(phase)
        display("All planned calls", vs)
        display("Of which split", [v for v in vs if int(v["groups"]) > 1])
        display("Of which original width", [v for v in vs if int(v["groups"]) == 1])
        if phase == "collector":
            for c in ("32", "64", "96"):
                display("Columns " + c, [v for v in vs if v["columns"] == c])
        for arm in ("kept", "thin"):
            display("Alternative " + arm, group(phase, arm))
        print()
        worst = min(vs, key=gain)
        print(
            f"Worst cell on {fmt(worst['gpu'])}, {worst['op']}, T per pass {worst['t']}, group count {worst['groups']}, {float(worst['stock_us']):.3f} to {float(worst['arm_us']):.3f} us."
        )
    print("\n## Pilot on generated sums\n")
    heading()
    for arm in ("half", "thin", "coarse", "group"):
        display(arm, group("cuts", arm))
    print(
        "\nThe pilot uses generated partial sums, so its gains are excluded from the final results. The separate 4096 and 8192 windows apply only to projections that launch the second kernel at T = 1024. The RTX 4090 did not select that launch for these nine weights at 1024."
    )
