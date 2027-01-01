from pathlib import Path
import csv, statistics as st

cells = list(csv.DictReader((Path(__file__).parent / "cells.csv").open()))


def sel(kit="", gpu="", live=False, run="", f=lambda x: True):
    return [
        x
        for x in cells
        if (not kit or x["kit"] == kit)
        and (not gpu or gpu == x["gpu"])
        and (not live or x["modeled"] == "1")
        and (not run or x["run"] == run)
        and f(x)
    ]


def fmt(y):
    return f"{y:+.2f}"


def stats(rows, label=""):
    ys = [float(x["gain_pct"]) for x in rows]
    if not ys:
        return ""
    xs = [float(x["gain_min_pct"]) for x in rows]
    p = [float(x["before_us"]) for x in rows]
    q = [float(x["after_us"]) for x in rows]
    return f"| {label} | {len(ys)} | {st.median(p):.3f} | {st.median(q):.3f} | {fmt(st.median(ys))}% | {fmt(st.median(xs))}% | {sum(y >= 5 for y in ys)} | {sum(y < 0 for y in ys)} | {fmt(min(ys))}% to {fmt(max(ys))}% |"


def ordered(rows, col):
    return sorted(set(x[col] for x in rows))


def head():
    return "| Trial | Cells | Median before us | Median after us | Paired speedup | Faster-control speedup | At least +5% | Below 0% | Range |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"


def overview():
    lines = [head()]
    for kit in ["wing", "zoom", "audit", "projection"]:
        for run in ordered(sel(kit), "run"):
            subset = sel(kit, run=run)
            for live in [False] if kit in ["wing", "zoom"] else [False, True]:
                rows = sel(kit, live=live, run=run)
                tag = run + " " + ("modeled" if live else "all")
                lines.append(stats(rows, tag))
                for g in ordered(rows, "gpu"):
                    lines.append(
                        stats([x for x in rows if x["gpu"] == g], g.replace("_", " "))
                    )
    return "\n".join(lines)


def bands():
    lines = [head()]
    for run in ordered(sel("audit"), "run"):
        for label, check in [
            ("13-24", lambda x: int(x["tokens"]) <= 24),
            ("25-32", lambda x: 25 <= int(x["tokens"]) <= 32),
            ("33-48", lambda x: 33 <= int(x["tokens"]) <= 48),
            ("64-96", lambda x: 64 <= int(x["tokens"]) <= 96),
            ("128-256", lambda x: 128 <= int(x["tokens"]) <= 256),
            ("Strided fallback", lambda x: int(x["ld"]) != int(x["k"])),
            ("Pair 1 order 0 mins 8", lambda x: int(x["mins"]) == 8),
            ("Pair 2 order 0 mins 16", lambda x: int(x["mins"]) == 16),
            (
                "Pair 2 order 0 mins 0",
                lambda x: int(x["pair"]) == 2 and int(x["mins"]) == 0,
            ),
            (
                "Pair 1 order 0 mins 0",
                lambda x: (x["pair"], x["order"], x["mins"]) == ("1", "0", "0"),
            ),
            ("Pair 1 order 1 mins 0", lambda x: x["order"] == "1"),
        ]:
            rows = sel("audit", run=run, live=label != "Strided fallback", f=check)
            lines.append(stats(rows, run + " " + label))
    return "\n".join(lines)


def examples():
    yield "| Run | Board | Shape | T | Stock us | Tree us | Candidate us | Paired speedup | Faster-control speedup |"
    yield "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"
    for x in cells:
        if (
            x["kit"] not in ["audit", "projection"]
            or x["k"] != "4096"
            or x["ld"] != x["k"]
            or x["mins"] != "8"
        ):
            continue
        if x["kit"] == "audit":
            if x["tokens"] not in ["32", "47", "64", "96", "256"]:
                continue
            shape = "Q4_K/Q5_K layout" + ("" if x["modeled"] == "1" else " *")
        elif x["op"] == "gate" and x["tokens"] in ["32", "96"]:
            shape = "Q4_K gate+up 12288"
        else:
            continue
        line = [x["run"], x["gpu"].replace("_", " "), shape, x["tokens"]]
        line.extend(
            f"{float(x[k]):.3f}" for k in ("before_us", "alternate_us", "after_us")
        )
        line.extend(f"{float(x[k]):+.2f}%" for k in ("gain_pct", "gain_min_pct"))
        yield "| " + " | ".join(line) + " |"


def comparison():
    yield "| Run | Board | Cells | Production | Split 128 | Split 256 | Production vs min(stock, tree) at least 5% |"
    yield "| --- | --- | ---: | ---: | ---: | ---: | ---: |"
    for run in ordered(sel("audit"), "run"):
        for gpu in [""] + ordered(sel("audit", run=run), "gpu"):
            rows = sel("audit", gpu=gpu, run=run, live=True)
            line = [run, gpu.replace("_", " ") or "All", str(len(rows))]
            line.extend(
                f"{st.median(float(x[k]) for x in rows):+.2f}%"
                for k in ("gain_pct", "sp128_pct", "sp256_pct")
            )
            line.append(str(sum(float(x["gain_min_pct"]) >= 5 for x in rows)))
            yield "| " + " | ".join(line) + " |"


def worst():
    yield "| Run | Board | Lowest modeled cell | Stock us | Candidate us | Paired speedup |"
    yield "| --- | --- | --- | ---: | ---: | ---: |"
    for kit in ["audit", "projection"]:
        for run in ordered(sel(kit), "run"):
            for gpu in ordered(sel(kit, run=run), "gpu"):
                x = min(
                    sel(kit, gpu=gpu, run=run, live=True),
                    key=lambda x: float(x["gain_pct"]),
                )
                name = f"{x['op']} K{x['k']} T{x['tokens']} pair {x['pair']} order {x['order']} mins {x['mins']}"
                yield f"| {run} | {gpu.replace('_', ' ')} | {name} | {float(x['before_us']):.3f} | {float(x['after_us']):.3f} | {float(x['gain_pct']):+.2f}% |"


def report():
    print("# Ring exact quantizer measurements")
    print("\n## Trials and profiles\n")
    print(overview())
    print("\n## Widths and layouts\n")
    print("\n".join(x for x in bands().splitlines() if x))
    print("\n## Warp variants relative to stock on modeled cells\n")
    print("\n".join(comparison()))
    print("\n## Lowest paired gain for each board on modeled cells\n")
    print("\n".join(worst()))
    print("\n## K 4096 examples\n")
    print(
        "An asterisk means synthetic for this profile. Model coverage in the first table may come from another codec with the same layout.\n"
    )
    print("\n".join(examples()))


if __name__ == "__main__":
    import sys

    sys.stdout.reconfigure(newline="")
    report()
