"""Check the exact kernel source, the host dispatch bounds, and the archived ELF comparison."""

import csv
from collections import Counter
import subprocess as sp
import sys
import tarfile
from pathlib import Path

root = Path(__file__).parent
repo = Path(sys.argv[1])
ref = "0d77e540047a21c940d3b6f7c04d5eec3e916f86"
leaf = "src/ops/gemma4_fused/gemma4_fused.cu"


def check(ok, *args):
    if not ok:
        raise ValueError(args)


base = sp.check_output(["git", "-C", str(repo), "show", ref + ":" + leaf]).decode()
new = (repo / leaf).read_text()
stock = base[
    base.index("__device__ __forceinline__ float gelu_tanh(") : base.index(
        "void launch_gelu_tanh_mul("
    )
]
candidate = new[
    new.index("// Stream a thin GeGLU") : new.index(
        "// A block owns a tile of one token column."
    )
]
check(stock in new.replace(candidate, ""), "original kernels or math changed")
ref_files = {}
for kit in ("hold", "rotate", "mixed", "chat"):
    with tarfile.open(root / "kits" / (kit + ".tgz")) as f:
        files = {
            k: f.extractfile(k).read().decode()
            for k in ("stock.cuh", "variant.cuh", "bf16_vector.cuh")
        }
    check(stock in files["stock.cuh"], kit, "stock")
    check(candidate in files["variant.cuh"], kit, "candidate")
    check(
        files["bf16_vector.cuh"]
        == (repo / "src/ops/common/bf16_vector.cuh").read_text(),
        kit,
        "packs",
    )
    if kit == "hold":
        ref_files = files
    check(files == ref_files, kit, "kernel files changed")

# The pre-existing wide return is structurally ahead of our thin branch.
prior = """    if (width >= 512 || (width % 256 == 0 && tokens <= 64)) {
        launch_gelu_tanh_mul(gate.data, gate.nb[1] / 4, up.data, up.nb[1] / 4, out, stream);
        return;
    }
"""
guard = """    if (tokens > 64 && width >= 64 && std::has_single_bit(unsigned(width)) &&
        gate.nb[1] == 2 * width && up.nb[1] % 8 == 0 && aligned_to(gate.data, 8) &&
        aligned_to(up.data, 8) && aligned_to(out.data, 8)) {"""
check(prior in base and prior + guard in new, "host dispatch")
check(new.count("gelu_tanh_mul_slices_kernel<<<") == 1, "other route")
check("if (t < 1 || t > 64 || n < 16" in new, "short PLE fusion")
expected = Counter()
for arch in ("75", "86", "89", "120a"):
    for pair, n in {"new": 4, "old": 3, "fallback": 3}.items():
        expected[arch, pair] = n
rows = list(csv.DictReader((root / "windows.csv").open()))
check(Counter((r["arch"], r["comparison"]) for r in rows) == expected, "coverage")
check(
    len({(r["arch"], r["comparison"], r["entry"]) for r in rows}) == len(rows),
    "duplicate entry",
)
for r in rows:
    check(
        r["actual_sha256"] == r["reference_sha256"]
        and r["same_text"] == "1"
        and r["actual_size"] == r["reference_size"]
        and int(r["actual_size"]) > 0,
        r,
    )
    check(r["nvcc"] == ("13.4.59" if r["arch"] == "120a" else "12.8.93"), r)
print(
    "Four frozen kits match, wide return precedes thin dispatch, 40 ELF comparisons agree."
)
