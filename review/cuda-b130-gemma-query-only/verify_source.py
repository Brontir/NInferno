"""Check source equivalence of device routines, host eligibility and ELF audit coverage."""

from pathlib import Path
import subprocess as sp
import sys, tarfile, csv
from collections import Counter

repo = Path(sys.argv[1])
root = Path(__file__).parent
commit = "0d77e540047a21c940d3b6f7c04d5eec3e916f86"
leaf = "src/ops/gemma4_fused/gemma4_fused.cu"


def check(ok, *why):
    if not ok:
        raise ValueError(why)


base = sp.check_output(["git", "-C", str(repo), "show", commit + ":" + leaf]).decode()
new = (repo / leaf).read_text()
orig = base[
    base.index("namespace ninferno::ops {") : base.index(
        "__device__ __forceinline__ float gelu_tanh("
    )
]
check(orig in new, "original QKV kernels")
a = new.index("// With shared KV the layer receives only Q.")
b = new.index("}\n", new.index("    store_features<E>(p.q_out", a)) + 2
cand = new[a:b]
check(
    "if (!kv_heads && !c.join_previous && (d == 256 || d == 512) && !(address & 15U) &&"
    in new,
    "eligibility",
)
check(
    "q_heads == groups * 8" in new and "if (q_heads / 4 <= device.sms / tokens)" in new,
    "planner",
)
check(new.count("gemma4_query_kernel<D,") == 2, "extra call")
for kit in ("qpilot", "qproof", "qrot"):
    with tarfile.open(root / "kits" / (kit + ".tgz")) as f:
        entry = f.extractfile("entry.cuh").read().decode()
        check(orig in entry, kit, "stock source")
        if kit != "qpilot":
            check(cand in entry, kit, "proposed source")
        for m in f:
            if not m.isfile() or not m.name.startswith("inc/"):
                continue
            local = next(
                repo / d / m.name[4:]
                for d in ("src", "include")
                if (repo / d / m.name[4:]).exists()
            )
            check(
                local.read_text(encoding="utf-8") == f.extractfile(m).read().decode(),
                kit,
                m.name,
            )
rows = list(csv.DictReader((root / "windows.csv").open()))
check(len({(r["arch"], r["comparison"], r["entry"]) for r in rows}) == 68, "ELF rows")
counts = Counter((r["arch"], r["comparison"]) for r in rows)
for arch in ("75", "86", "89", "120a"):
    for pair, n in (("old", 4), ("new", 8), ("fallback", 5)):
        check(counts[arch, pair] == n, arch, pair)
for r in rows:
    check(
        r["same_text"] == "1"
        and r["actual_size"] == r["reference_size"]
        and r["actual_sha256"] == r["reference_sha256"],
        r,
    )
print(
    "Stock and proposed kernels, included headers, launch predicates and 68 ELF checks agree."
)
