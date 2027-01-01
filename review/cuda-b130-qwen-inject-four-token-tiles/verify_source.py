"""Audit producer, launch policy, arithmetic, controls and saved Windows text digests."""

from pathlib import Path
import subprocess as sp
import sys, tarfile, csv
from collections import Counter

repo = Path(sys.argv[1])
root = Path(__file__).parent
sample = "8a54a60bd12c6de3578a99a37ee88f5fdebd136c"
commit = "2727af5839946619ad7cd9c51e4bc0475e9b242f"
old = "a2adb5f45be6d38d7e8481efb09e1c6f79e1aa8c"
leaf = "src/ops/qwen4_hc/qwen4_hc.cu"


def check(ok, *why):
    if not ok:
        raise ValueError(why)


def before(rev, path=leaf):
    return (
        sp.check_output(["git", "-C", str(repo), "show", rev + ":" + path])
        .decode()
        .replace("\r\n", "\n")
    )


def section(src, a, b="\n}"):
    i = src.index(a)
    return src[i : src.index(b, i)]


def kernel(src, name):
    return (
        section(src, "__global__ void __launch_bounds__(kNormThreads)\n    " + name)
        + "\n}"
    )


base = before(commit)
active = (repo / leaf).read_text(encoding="utf-8")
for path in [
    leaf,
    "src/ops/qwen4_hc/weights.cuh",
    "include/ninferno/ops/qwen4_hc.h",
    "src/core/pdl.cuh",
    "src/convert/gguf_model.cpp",
    "src/convert/qwen4.cpp",
    "src/models/qwen3_5/load/qwen4.cpp",
    "src/models/qwen3_5/qwen4_weights.cpp",
    "src/models/qwen3_5/execution/text.cpp",
    "src/models/qwen3_5/execution/prepare.h",
]:
    check(before(sample, path) == before(commit, path), path)
stock = kernel(base, "inject_rows_kernel")
pair = kernel(before(old), "inject_pair_kernel")
tile = section(active, "// A prompt tile reuses", "// mixed[c, t] =")
check(stock in active, "fallback unchanged")
check(
    "kQwen4HcStreams = 4;" in before(commit, "include/ninferno/ops/qwen4_hc.h")
    and "constexpr int S = kQwen4HcStreams;"
    in before(commit, "src/ops/qwen4_hc/weights.cuh"),
    "streams",
)
check("constexpr int kNormThreads = 512;" in active, "block")
for name in ["cross", "hold"]:
    with tarfile.open(root / "kits" / (name + ".tgz")) as archive:
        entry = archive.extractfile("entry.cuh").read().decode()
        main = archive.extractfile("main.cu").read().decode()
        for code in (
            stock,
            pair,
            section(active, "__device__ __forceinline__ float warp_sum(float") + "\n}",
        ):
            check(code in entry, name, "common")
        check(
            "constexpr int S = 4;" in entry
            and "constexpr int kNormThreads = 512;" in entry,
            name,
            "geometry",
        )
        if name == "hold":
            for code in (
                tile,
                section(active, "__device__ __forceinline__ float sigmoidf_") + "\n}",
                section(
                    active,
                    "template <bool Joined>\n__global__ void lo_contiguous_kernel",
                )
                + "\n}",
            ):
                check(code in entry, name, "production")
            pdl = before(commit, "src/core/pdl.cuh")
            check(
                section(
                    pdl, "struct LaunchConfig", "} // namespace ninferno::pdl"
                ).replace("device_class().features.pdl", "NINFERNO_BUILD_ARCH >= 90")
                in entry,
                name,
                "launch",
            )
            check(
                "tile_inject(K, t, sms)" in main
                and "dim3(S/2,1+(t-1)/4)" in "".join(main.split()),
                name,
                "geometry",
            )
text = "".join(active.split())
for mark in (
    "tile_inject(K,tokens,device_class().sms)",
    "pdl::launch_dependent({dim3(S/2,1+(tokens-1)/4),dim3(kNormThreads),0,stream},inject_tokens_kernel,w,x,K,inject,tokens)",
    "K>=16*kNormThreads&&tokens>=2*sms",
    "if(!qwen4_hc_takes(Qwen4HcForm::Fused,weights)){returnQwen4HcForm::Unfused;}",
):
    check(mark in text, mark)
route = before(commit, "src/models/qwen3_5/execution/text.cpp")
for name in (
    "mix(block_q.hc_attention, false, mixed);",
    "mix(block_q.hc_ffn, false, mixed);",
    "ops::qwen4_hc_mix(entry, m.weights, eps, m.policy",
):
    check(name in route, name)
check(
    "weights.up.k != kQwen4HcRank || weights.inject.data != nullptr" in active,
    "unfused route",
)
check(
    "w.inject ? tensor(*w.inject)"
    in before(commit, "src/models/qwen3_5/execution/prepare.h"),
    "binding",
)
rows = list(csv.DictReader((root / "windows.csv").open()))
counts = Counter((r["arch"], r["comparison"]) for r in rows)
check(
    len(set((r["arch"], r["comparison"], r["entry"]) for r in rows)) == len(rows),
    "unique ELF",
)
for arch in ("86", "89", "120a"):
    for side, n in [("old", 2), ("new", 3), ("fallback", 2)]:
        check(counts[arch, side] == n, arch, side)
for r in rows:
    check(
        r["same_text"] == "1"
        and r["actual_size"] == r["reference_size"]
        and r["actual_sha256"] == r["reference_sha256"],
        r,
    )
print("Candidate, controls, dispatch and", len(rows), "ELF text checks agree.")
for name in ["hcSpecificAudit.log", "audithcaudit1037.log"]:
    obj = 1 if name == "hcSpecificAudit.log" else 2
    check(
        (root / name).read_text().strip()
        == f"pdl audit: {obj} objects, 117 kernels with griddepcontrol.wait, 0 (kernel, parameter) pairs read before the wait and not allowed",
        name,
    )
