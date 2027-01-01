"""Check the exact combine definitions used for the last GPU run."""

from pathlib import Path
import sys, tarfile

r = Path(__file__).parent
repo = Path(sys.argv[1])
s = (repo / "src/ops/moe/moe_route.cu").read_text(encoding="utf-8")
with tarfile.open(r / "kits/limit.tgz") as f:
    body = f.extractfile("kernel.cuh").read().decode()
    body = body.replace("    if constexpr (Multi) ++strip_launched;\n", "")
    parts = [
        s[
            s.index("// Grid (token, run of 64") : s.index(
                "} // namespace\n\nvoid launch_select("
            )
        ],
        s[s.index("void launch_combine(const CombineArgs") :],
    ]
    if not all(body.count(fragment) == 1 for fragment in parts):
        raise ValueError("combine body or launch guard differs")
    for name in ("ops/moe/moe_internal.h", "core/pdl.cuh", "core/weight.h"):
        content = f.extractfile("inc/" + name).read()
        if name == "ops/moe/moe_internal.h":
            content = content[
                content.index(b"struct CombineArgs {") : content.index(
                    b"struct GemmArgs {"
                )
            ]
        if content not in (repo / "src" / name).read_bytes().replace(b"\r\n", b"\n"):
            raise ValueError(name)
print(
    "Confirmed combine kernels, active guards, host launches, argument layout and PDL helpers."
)
