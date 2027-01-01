"""Check source equivalence of device routines, host eligibility and ELF audit coverage."""

from pathlib import Path
import subprocess as sp
import sys, tarfile, csv
from collections import Counter

repo = Path(sys.argv[1])
root = Path(__file__).parent
commit = "ed4406f4e65e5543b89f468d46144db6d899b633"
leaf = "src/ops/gemma4_fused/gemma4_fused.cu"


def check(ok, *why):
    if not ok:
        raise ValueError(why)


base = sp.check_output(["git", "-C", str(repo), "show", commit + ":" + leaf]).decode()
new = (repo / leaf).read_text()
parts = []
for start, end in [
    ("// Whole stripes need only", "template <class Run>"),
    (
        "template <int Block, int Passes, bool FourTerms, bool Whole = false>\n__device__ __forceinline__ void\nrounded_output",
        "template <int Block, int Passes, bool FourTerms, bool Quantized",
    ),
    (
        "template <int Block, int Passes, bool FourTerms, bool Normalize>\n__global__ void vision_norm_kernel",
        "} // namespace\n\nnamespace {\n\n// One prepare call.",
    ),
]:
    part = base[base.index(start) : base.index(end, base.index(start))].strip()
    if "rounded_output" in start:
        part = part[: part.index("\n}") + 2]
    check(part in new, start)
    parts.append(part)
a = new.index("// Two virtual workers per lane")
candidate = new[
    a : new.index("} // namespace\n\nnamespace {\n\n// One prepare call.", a)
]
check(
    "if (d <= 1280 && d % 64 == 0 && std::int64_t(d) * t <= (1 << 20) && device_class().features.mma_bf16_native)"
    in " ".join(new.split()),
    "admission",
)
for n in [3, 4, 5]:
    check(f"paired.template operator()<{n}>()" in new, n)


def strip(s):
    return "".join(s.split())


for kit in ("vision", "packed", "narrow", "rotate", "bound", "aligned"):
    with tarfile.open(root / "kits" / (kit + ".tgz")) as f:
        entry = f.extractfile("entry.cuh").read().decode()
        for part in parts:
            check(part in entry, kit, part[:40])
        if kit in ("narrow", "rotate", "bound", "aligned"):
            check(strip(candidate) in strip(entry), kit, "candidate")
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
check(len({(r["arch"], r["comparison"], r["entry"]) for r in rows}) == 112, "ELF rows")
counts = Counter((r["arch"], r["comparison"]) for r in rows)
for arch in ("75", "86", "89", "120a"):
    for pair, n in (("old", 4), ("new", 10), ("fallback", 14)):
        check(counts[arch, pair] == n, arch, pair)
for r in rows:
    check(
        r["same_text"] == "1"
        and r["actual_size"] == r["reference_size"]
        and r["actual_sha256"] == r["reference_sha256"],
        r,
    )
print(
    "Stock and proposed kernels, included headers, launch predicates and 112 ELF checks agree."
)
