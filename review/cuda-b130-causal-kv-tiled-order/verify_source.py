"""Check source equivalence of device routines, host eligibility and ELF audit coverage."""

from pathlib import Path
import subprocess as sp
import sys, tarfile, csv
from collections import Counter

repo = Path(sys.argv[1])
root = Path(__file__).parent
commit = "0d77e540047a21c940d3b6f7c04d5eec3e916f86"
leaf = "src/ops/softmax_attention/dense/causal_cache/kv_move.cu"


def check(ok, *why):
    if not ok:
        raise ValueError(why)


base = sp.check_output(["git", "-C", str(repo), "show", commit + ":" + leaf]).decode()
new = (repo / leaf).read_text()
orig = base[
    base.index("namespace ninferno::ops::detail {") : base.index("} // namespace\n")
]
check(orig in new, "original device entries")
a = new.index(
    "template <int K, int V, int KS, int VS>\n__global__ __launch_bounds__(kMoveBlock) void causal_kv_move_batch_kernel"
)
b = new.index("} // namespace\n", a)
candidate = new[a:b]
check(
    "if (args.batch >= 4)" in new and "const int threads = (words + 31) & ~31;" in new,
    "host admission",
)
check(
    new.count("fixed.template operator()") == 7
    and "causal_kv_move_kernel<0, 0, 0, 0>" in new,
    "layout coverage",
)


def strip(s):
    return "".join(s.split())


for kit in ("move", "short", "tiled"):
    with tarfile.open(root / "kits" / (kit + ".tgz")) as f:
        entry = f.extractfile("entry.cuh").read().decode()
        check(orig in entry, kit, "stock source")
        if kit == "tiled":
            # The benchmark outlines the same plane copies in a force-inlined helper.
            # Keep them explicit in the patch so existing fallbacks keep their device text.
            start = entry.index("copy_fixed(")
            helper = entry[entry.index("{", start) + 1 : entry.index("}\n\n", start)]
            body = entry[
                entry.rindex("template <int K, int V, int KS, int VS>") : entry.rindex(
                    "\n}}"
                )
            ]
            body = body.replace(
                "copy_fixed<K, V, KS, VS>(layer, args.heads, from, to);",
                "const int heads = args.heads;" + helper,
            )
            check(strip(body) == strip(candidate), kit, "proposed source")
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
check(len({(r["arch"], r["comparison"], r["entry"]) for r in rows}) == 116, "ELF rows")
counts = Counter((r["arch"], r["comparison"]) for r in rows)
for arch in ("75", "86", "89", "120a"):
    for pair, n in (("old", 7), ("new", 14), ("fallback", 8)):
        check(counts[arch, pair] == n, arch, pair)
for r in rows:
    check(
        r["same_text"] == "1"
        and r["actual_size"] == r["reference_size"]
        and r["actual_sha256"] == r["reference_sha256"],
        r,
    )
print(
    "Stock and proposed kernels, included headers, launch predicates and 116 ELF checks agree."
)
