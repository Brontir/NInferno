"""Verify the final proposal and dispatcher against the current source checkout."""

from pathlib import Path
import tarfile, sys

r = Path(sys.argv[1]) / "src/ops/moe"
s = (r / "moe_route.cu").read_text()
kernel = s[
    s.index("// Distribute a row across") : s.index(
        "// The same for at most 32 C experts"
    )
]
i = s.index("    if (select.experts > 256", s.index("void launch_select_plan("))
j = s.index("        const auto kernel = select.sigmoid", i)
wrapper = (
    """void proposed_launch(const SelectArgs& select,const PlanArgs& plan,cudaStream_t stream){
"""
    + s[i:j]
    + """
 }
 throw std::runtime_error("softmax path not selected");
}
"""
)
body = (
    (kernel + wrapper)
    .replace("select_plan_wide_kernel", "proposed_wide_kernel")
    .replace("CUDA_CHECK(", "check(")
)

candidate = (
    "namespace ninferno::ops::detail::moe {\nnamespace {\n" + body + "\n}\n}\n"
).encode()
with tarfile.open(Path(__file__).parent / "kits/nostep.tgz") as f:
    if f.extractfile("candidate.cuh").read() != candidate:
        raise ValueError("isolated kernel or launcher differs")
    for h in ["moe_route.cuh", "moe_internal.h"]:
        if (r / h).read_text().encode() != f.extractfile("inc/ops/moe/" + h).read():
            raise ValueError(h)
print("Confirmed selected kernel, launch guard and shared selector")
