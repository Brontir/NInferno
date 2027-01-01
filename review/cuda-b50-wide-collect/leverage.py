"""Conditional time leverage at 4096 and 8192 tokens. These are isolated projection estimates."""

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
        if kit not in ("proof", "guard"):
            continue
        values = collections.defaultdict(dict)
        with (root / "samples" / label / gpu / "run.csv").open() as f:
            for x in csv.DictReader(f):
                if x["order"].startswith(("4096_", "8192_")) and x["arm"] in (
                    "stock",
                    "split",
                ):
                    values[x["order"]][x["arm"], int(x["turn"])] = float(x["us"])
        for phase, v in sorted(values.items()):
            tokens, name = phase.split("_", 1)
            s = [v["stock", i] for i in range(turns)]
            p = [v["split", i] for i in range(turns)]
            dm = median(a - b for a, b in zip(s, p))
            n = len(shapes[name]["layers"])
            estimate = n * dm / 1000
            yield [
                gpu,
                tokens,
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
        "gpu,tokens,quantized_model,matrix,matching_trunk_layers,stock_us,split_us,paired_saving_us,conditional_ms,elapsed_ms_at_0.3pct".split(
            ","
        )
    )
    w.writerows(rows())
