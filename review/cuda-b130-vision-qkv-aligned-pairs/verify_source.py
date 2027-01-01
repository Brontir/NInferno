"""Check source equivalence of device routines, host eligibility and ELF audit coverage."""

from pathlib import Path
import subprocess as sp
import sys, tarfile, csv
from collections import Counter

repo = Path(sys.argv[1])
root = Path(__file__).parent
commit = "ed4406f4e65e5543b89f468d46144db6d899b633"
leaf = "src/ops/gemma4_vision/gemma4_vision.cu"


def check(ok, *why):
    if not ok:
        raise ValueError(why)


base = sp.check_output(["git", "-C", str(repo), "show", commit + ":" + leaf]).decode()
new = (repo / leaf).read_text()
start = "constexpr int kQkvWarps ="
end = "constexpr int kPoolThreads ="
part = base[base.index(start) : base.index(end)]
check(part in new, "original QKV kernels")
a = new.index("// One warp per head. The norm trees")
candidate = new[a : new.index(end, a)].strip()
check("std::int64_t(tokens) * heads >= 16 * device_class().sms" in new, "occupancy")
check(
    "if ((head_dim == 64 || head_dim == 72) && heads <= 65535 * kTileHeads)" in new,
    "eligibility",
)
check("vision_head_warp<D><<<grid, kTileHeads * 32, 0, stream>>>(p)" in new, "warp")
check("vision_head_tile<D><<<grid, kTileHeads * 96, 0, stream>>>(p)" in new, "fallback")
for kit in ("axial", "brace"):
    with tarfile.open(root / "kits" / (kit + ".tgz")) as f:
        entry = f.extractfile("entry.cuh").read().decode()
        check(part in entry, kit, "stock")
        if kit == "brace":
            check(candidate in entry, kit, "candidate")
rows = list(csv.DictReader((root / "windows.csv").open()))
check(len({(r["arch"], r["comparison"], r["entry"]) for r in rows}) == 44, "ELF rows")
counts = Counter((r["arch"], r["comparison"]) for r in rows)
for arch in ("75", "86", "89", "120a"):
    for pair, n in (("old", 3), ("new", 5), ("fallback", 3)):
        check(counts[arch, pair] == n, arch, pair)
for r in rows:
    check(
        r["same_text"] == "1"
        and r["actual_size"] == r["reference_size"]
        and r["actual_sha256"] == r["reference_sha256"],
        r,
    )
print(
    "Stock and proposed kernels, included headers, launch predicates and 44 ELF checks agree."
)
