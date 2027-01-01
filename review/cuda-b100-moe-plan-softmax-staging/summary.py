"""Print the softmax route screen, ranking counterexamples and paired confirmation."""

from pathlib import Path
import csv
from statistics import median

rows = list(csv.DictReader(Path(__file__).with_name("cells.csv").open()))


def group(kit, arm, gpu=None, k=None, chain=0):
    return [
        r
        for r in rows
        if r["kit"] == kit
        and (arm == r["arm"] or arm == None)
        and (gpu == None or r["gpu"] == gpu)
        and (not k or int(r["k"]) == k)
        and int(r["chain"]) == chain
    ]


def table():
    print(
        "| Population | N | >=5% | Before us | After us | Median | Min | Max | Sum gain |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")


def add(name, rr, ctrl=False):
    if not rr:
        return
    g = [float(r["vs_control_pct" if ctrl else "gain_pct"]) for r in rr]
    a = [float(r["control_us" if ctrl else "stock_us"]) for r in rr]
    b = [float(r["candidate_us"]) for r in rr]
    print(
        f"| {name} | {len(g)} | {sum(v >= 5 for v in g)} | {median(a):.3f} | {median(b):.3f} | {median(g):+.2f}% | {min(g):+.2f}% | {max(g):+.2f}% | {100 * (sum(a) / sum(b) - 1):+.2f}% |"
    )


def gpus(kit):
    return sorted({r["gpu"] for r in rows if r["kit"] == kit})


print("# Short softmax routing on Qwen3.8 Flash-Next\n")
print(
    "Each cell represents one route. Chain rows include the upstream SIMT BF16 gate projection. Before and after columns are medians of cell times. Paired gains are computed from the original mirrored cycles. The sum gain weights each reported shape once.\n"
)
print("## Final code with two real gate matrices and a fresh activation seed\n")
table()
for title, k, d in [
    ("Selection K10", 10, 0),
    ("Gate and selection K10", 10, 1),
    ("K8 controls", 8, 0),
]:
    rr = group("nostep", "candidate", k=k, chain=d)
    add(title, rr)
    for gpu in gpus("nostep"):
        add(title + " " + gpu, [r for r in rr if r["gpu"] == gpu])
    if k == 10:
        for t in range(1, 9):
            add(title + " T" + str(t), [r for r in rr if int(r["t"]) == t])
        add(title + " versus isolated adaptive control", rr, True)
print("\n## T1 projection share and potential savings\n")
print(
    "| GPU | Stock selection us | Staged us | Paired gain | Gate + stock us | Gate + staged us | Paired gain | Share before | 48 calls saved us |"
)
print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
for gpu in gpus("nostep"):

    def med(d, name):
        return median(
            float(r[name])
            for r in group("nostep", "candidate", gpu, 10, d)
            if int(r["t"]) == 1
        )

    a, b, g, c, d, h = [
        med(q, k) for q in range(2) for k in ["stock_us", "candidate_us", "gain_pct"]
    ]
    print(
        f"| {gpu} | {a:.3f} | {b:.3f} | {g:+.2f}% | {c:.3f} | {d:.3f} | {h:+.2f}% | {100 * a / c:.1f}% | {48 * (c - d):.2f} |"
    )
print(
    "\nOnly the projection and route are included. The separate timing ratio estimates selection share. Forty-eight calls assumes every layer takes this path with no effects from overlapping streams. Model throughput was not measured.\n"
)
print("\n## Rejected repeat reduction in the shared selector\n")
table()
for gpu in gpus("adapt"):
    for arm in ["candidate", "adaptive"]:
        label = "repeat" if arm == "candidate" else arm
        add(gpu + " " + label + " selection", group("adapt", arm, gpu, 10))
        add(gpu + " " + label + " chain", group("adapt", arm, gpu, 10, 1))
print("\n## Fixed two warps per row versus adaptive groups\n")
table()
for gpu in gpus("proof"):
    for arm in ["candidate", "adaptive"]:
        label = "fixed" if arm == "candidate" else arm
        add(gpu + " " + label + " selection", group("proof", arm, gpu, 10))
        add(gpu + " " + label + " chain", group("proof", arm, gpu, 10, 1))
print("\n## Mixed screen with Qwen3.8 gate matrices\n")
table()
for arm in ["vary", "fixed", "q3", "q4", "fixedq3"]:
    for gpu in gpus("mixed"):
        add(gpu + " " + arm + " selection", group("mixed", arm, gpu, 10))
        add(gpu + " " + arm + " chain", group("mixed", arm, gpu, 10, 1))
print("\n## First screen on generated scores\n")
table()
for gpu in gpus("pilot"):
    for arm in ["known", "coop8", "coop16"]:
        add(gpu + " " + arm, group("pilot", arm, gpu))
print("\n## Bounded rank queues on generated scores\n")
table()
for gpu in gpus("rank"):
    for arm in ["known", "q2", "q3", "q4"]:
        add(gpu + " " + arm, group("rank", arm, gpu))
