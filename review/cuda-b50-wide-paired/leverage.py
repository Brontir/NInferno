"""Conditional time leverage at 4096 tokens. These are isolated projection estimates."""

from pathlib import Path
import collections, csv, json, sys
from statistics import median

root = Path(__file__).parent
models = {
    "q4k_q4": "Qwen4-35B-UD-IQ2_XXS",
    "q5k_q4": "Qwen4-35B-UD-IQ1_M",
    "q4k_nm": "Nemotron3.5-30B-IQ3_XXS",
    "q4k_ink": "Inkling2-Mini-UD-IQ3_XXS",
    "q5k_ink": "Inkling2-Mini-UD-IQ3_XXS",
    "q5k_q35": "Qwen3.5-9B-Q4_K_M",
    "gate4096": "Qwen3.5-9B-Q4_K_M",
    "q5k_q36": "Qwen3.6-27B-Q4_K_M",
    "down17408": "Qwen3.6-27B-Q4_K_M",
}
shapes = json.loads((root / "shapes.json").read_text())


def rows():
    for label, kit, gpu, turns, seed in json.loads((root / "runs.json").read_text()):
        if kit != "fleetproj":
            continue
        values = collections.defaultdict(dict)
        with (root / "samples" / label / gpu / "run.csv").open() as f:
            for x in csv.DictReader(f):
                if x["t"] == "1024" and x["arm"] in ("stock", "paired"):
                    values[x["order"]][x["arm"], int(x["turn"])] = float(x["us"])
        for name, v in sorted(values.items()):
            s = [v["stock", i] for i in range(turns)]
            p = [v["paired", i] for i in range(turns)]
            dm = median(a - b for a, b in zip(s, p))
            n = len(shapes[name]["layers"])
            estimate = 4 * n * dm / 1000
            yield [
                gpu,
                models[name],
                name,
                n,
                f"{median(s):.6f}",
                f"{median(p):.6f}",
                f"{dm:.6f}",
                f"{estimate:.5f}",
                f"{max(estimate, 0) / 0.003:.3f}",
            ]


if __name__ == "__main__":
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(
        "gpu,quantized_model,matrix,matching_trunk_layers,stock_t1024_us,paired_t1024_us,median_saved_us,conditional_4096_saved_ms,baseline_ms_for_0.3pct_time".split(
            ","
        )
    )
    w.writerows(rows())
