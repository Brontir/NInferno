"""Check source equivalence of device routines, host eligibility and ELF audit coverage."""

from pathlib import Path
import subprocess as sp
import sys, tarfile, csv
from collections import Counter

repo = Path(sys.argv[1])
root = Path(__file__).parent
commit = "ed4406f4e65e5543b89f468d46144db6d899b633"
leaf = "src/ops/inkling2/inkling2.cu"


def check(ok, *why):
    if not ok:
        raise ValueError(why)


base = sp.check_output(["git", "-C", str(repo), "show", commit + ":" + leaf]).decode()
new = (repo / leaf).read_text()
kv = (repo / "src/ops/softmax_attention/gemma4/kernel.cuh").read_text()
append = kv[
    kv.index(
        "template <int D>\n__launch_bounds__(256) __global__\n    void gemma4_kv_append_kernel"
    ) : kv.index("// FP8 planes: one warp per row")
]
orig = base[
    base.index("struct PrepareCache {") : base.index(
        "// One block owns the consecutive inputs"
    )
]
# Timings predate the integration of short projections, sink and controller
# changes. Reject any drift in the measured route or the reference case.
timed = "0d77e540047a21c940d3b6f7c04d5eec3e916f86"
for name, lo, hi in [
    (leaf, "struct PrepareCache {", "// One block owns the consecutive inputs"),
    ("src/models/inkling2/pass.cu", "Tensor q3(q.data", 'see("node_83", context)'),
    (
        "tests/ops/test_inkling2.cpp",
        "int prepare_append_case(",
        "int conv_prepare_case(",
    ),
]:

    def extract(version):
        blob = sp.check_output(
            ["git", "-C", str(repo), "show", version + ":" + name]
        ).decode()
        start = blob.index(lo)
        return blob[start : blob.index(hi, start)]

    check(extract(timed) == extract(commit), name, "changed upstream")
check(orig in new, "original device entries")
a = new.index("// After the filters there")
candidate = new[a : new.index("// One block owns the consecutive inputs", a)]
path = (repo / "src/models/inkling2/pass.cu").read_text()
check(
    "const bool append = !observe && D == 128 && Dr == 16 && Hkv >= 2 && Hkv <= 16"
    in path
    and "if (append && n > 128)" in path
    and "ops::inkling2_prepare_to_cache(q3, k3, v3" in path,
    "admission",
)
check(
    "prepare_to_cache_kernel<<<grid, 128, 0, stream>>>(p)" in new
    and "(p.q_heads + 2 * p.kv_heads + 3) / 4" in new,
    "grid",
)
for kit in ("stripe", "direct", "gains"):
    with tarfile.open(root / "kits" / (kit + ".tgz")) as f:
        entry = f.extractfile("entry.cuh").read().decode()
        check(orig in entry and append in entry, kit, "stock")
        if kit == "gains":
            check(candidate in entry, kit, "candidate")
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
check(len({(r["arch"], r["comparison"], r["entry"]) for r in rows}) == 28, "ELF rows")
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
