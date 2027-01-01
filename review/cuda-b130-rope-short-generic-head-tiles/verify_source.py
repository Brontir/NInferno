"""Compare the complete CUDA header closure and production launch gates, then check ELF audit coverage."""

from pathlib import Path
import subprocess as sp
import sys, tarfile, csv
from collections import Counter

repo = Path(sys.argv[1])
root = Path(__file__).parent
commit = "a441c49ca436cce2f08ec9bf0f207c0695065222"


def check(ok, *why):
    if not ok:
        raise ValueError(why)


def before(f):
    return (
        sp.check_output(["git", "-C", str(repo), "show", commit + ":src/" + f])
        .decode()
        .replace("\r\n", "\n")
    )


for kit in ("twist", "turn", "short"):
    with tarfile.open(root / "kits" / (kit + ".tgz")) as f:
        names = [m.name for m in f if m.name.startswith("inc/")]
        check(
            "inc/ops/kernel/rope.cuh" in names
            and "inc/ops/kernel/rope_limits.h" in names,
            names,
        )
        for name in names:
            rel = name[4:]
            file = (
                (repo / "src" / rel)
                if (repo / "src" / rel).exists()
                else repo / "include" / rel
            )
            text = file.read_text(encoding="utf-8") if kit == "short" else before(rel)
            check(f.extractfile(name).read().decode() == text, kit, rel)
        if kit == "short":
            main = f.extractfile("main.cu").read().decode()
            check(
                "rope_r64_tiles(64, q, k, t, sms)" in main
                and "rope_r64_kernel<<<" in main,
                kit,
            )
s = (repo / "src/ops/launcher/rope.cu").read_text()
check("rope_r64_tiles(rotary_dim, q_heads, k_heads, tokens," in s, "schedule")
check(
    "rope_r64_kernel<<<dim3(tokens, tiles), 32 * kRopeTileHeads, 0, stream>>>" in s,
    "launch",
)
check(
    s[: s.index("void launch_generic(")]
    == before("ops/launcher/rope.cu").split("void launch_generic(")[0],
    "fixed routes",
)
rows = list(csv.DictReader((root / "windows.csv").open()))
check(
    len({(r["arch"], r["comparison"], r["entry"]) for r in rows}) == 28, "ELF entries"
)
counts = Counter((r["arch"], r["comparison"]) for r in rows)
for arch in ("75", "86", "89", "120a"):
    for pair, n in (("old", 2), ("new", 3), ("fallback", 2)):
        check(counts[arch, pair] == n, arch, pair)
for r in rows:
    check(
        r["same_text"] == "1"
        and r["actual_size"] == r["reference_size"]
        and r["actual_sha256"] == r["reference_sha256"],
        r,
    )
print(
    "Stock and proposed kernels, included headers, launch predicates and 28 ELF checks agree."
)
