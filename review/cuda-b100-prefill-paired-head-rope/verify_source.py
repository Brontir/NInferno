"""Audit kernel and launcher provenance in bound.tgz against a patched checkout."""

import re, sys, tarfile, csv
from pathlib import Path

r = Path(__file__).parent
repo = Path(sys.argv[1])
src = repo / "src/ops/rmsnorm_rope"


def check(expr, label):
    if not expr:
        raise ValueError(label)


def norm(s):
    return re.sub(r"\s+", " ", s).strip()


with tarfile.open(r / "kits/bound.tgz") as f:

    def read(name):
        return f.extractfile(name).read().decode()

    harness = read("candidate.cuh")
    for name in ("d128.cuh", "d256.cuh"):
        check((src / name).read_text() == read("inc/ops/rmsnorm_rope/" + name), name)
    for name, begin in [
        ("launch.cu", "template <int QHeads, int KHeads>\nvoid launch_text("),
        ("rmsnorm_rope.cpp", "constexpr std::int32_t kFusedTextDefaultMaximumTokens"),
    ]:
        s = (src / name).read_text()
        i = s.index(begin)
        part = s[i : s.index("\n}", i) + 2]
        check(
            norm(part.replace("kTextPairCacheFraction", "fraction")) in norm(harness),
            name,
        )
    check(
        "kTextHeadsPerBlock = 3;" in (src / "launch.h").read_text(), "heads per block"
    )
    check(
        "kTextHeadDim   = 256;" in (src / "rmsnorm_rope.cpp").read_text(), "head width"
    )
    # The timed paired code is unchanged. The released one-head arm restores the stock exit order.
    timed = read("inc/ops/rmsnorm_rope/kernel.cuh")
    k = (src / "kernel.cuh").read_text()

    def replace_index(s):
        return (
            s[: s.index("    static_assert(PerWarp")]
            + s[s.index("    const bool query                          = combined") :]
        )

    check(replace_index(k) == replace_index(timed), "kernel body")

    def pair_index(s):
        start = s.index("    static_assert(PerWarp")
        stop = s.index(
            "    const bool query                          = combined", start
        )
        pre, body = s[start:stop].split("    } else {")
        block = pre.split("    if constexpr (PerWarp == 1)")[0] + body
        block = block.replace("const int lane", "lane").replace(
            "int token, combined, lane;", "int token, combined;"
        )
        if block.count("int token, combined;") != 1:
            raise ValueError("stripe indexing")
        block = block.replace("int token, combined;", "")
        return [
            norm(line)
            for line in block.splitlines()
            if line.strip() not in ("", "}") and not line.strip().startswith("//")
        ]

    check(pair_index(k) == pair_index(timed), "paired indexing")
rows = list(csv.DictReader((r / "windows.csv").open()))
check(
    len(rows) == 108
    and all(
        row["same_text"] == "1" and row["actual_sha256"] == row["reference_sha256"]
        for row in rows
    ),
    "device words",
)
print(
    "OK, exact paired body, launch, width helper and",
    len(rows),
    "unlinked device text hashes",
)
