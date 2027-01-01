"""Verify the final isolated candidate body against an applied NInferno patch."""

from pathlib import Path
import tarfile
import sys

r = Path(sys.argv[1]) / "src/ops/moe"
helper = (r / "moe_route.cuh").read_text()
scratch = helper[
    helper.index("struct WideScratch") : helper.index(
        "inline constexpr int kWideExperts"
    )
]
main = helper[
    helper.index("template <int PerLane, bool Standalone") : helper.index(
        "// The lanes' arrays sized"
    )
]
anchor = (r / "moe_route.cu").read_text()
kernel = anchor[
    anchor.index("template <int Warps, bool SigmoidWindow = false") : anchor.index(
        "// The same for at most 32 C experts"
    )
]
wrapper = anchor[
    anchor.index("bool try_projected_plan(") : anchor.index("void launch_select_plan(")
].replace("CUDA_CHECK(", "check(")
src = scratch + main + kernel + wrapper
src = (
    src.replace("WideScratch", "ProposedScratch")
    .replace("select_token_lanes", "proposed_lanes")
    .replace("select_plan_wide_kernel", "proposed_wide_kernel")
    .replace("try_projected_plan", "launch_now")
)
candidate = (
    "namespace ninferno::ops::detail::moe {\nnamespace {\n" + src + "\n}\n}\n"
).encode()

with tarfile.open(Path(__file__).parent / "kits/safe.tgz") as f:
    if f.extractfile("candidate.cuh").read() != candidate:
        raise ValueError("isolated candidate differs from the patch")
print("Confirmed projected selection helper, kernel and dispatcher")
