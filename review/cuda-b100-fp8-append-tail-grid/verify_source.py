"""Check the supplied branch against the tested device code and stock control."""

import csv
import subprocess as sp
import sys
import tarfile
from collections import Counter
from pathlib import Path

root = Path(__file__).parent
repo = Path(sys.argv[1])
commit = "3a461a21d015054f7bc0265b35ed5e52ac751239"
g64 = (root / "kits/gfinal.tgz").is_file()
kit = "gfinal" if g64 else "fproof"
dir_ = "ops/kv_cache/append/"
path = "src/" + dir_ + "kernel.cuh"
old = sp.check_output(["git", "-C", str(repo), "show", commit + ":" + path]).decode()
new = (repo / path).read_text(encoding="utf-8")


def check(ok, *msg):
    if not ok:
        raise ValueError(msg)


def cut(s):
    anchor = s.index("void kv_cache_append_full_fp8_page_kernel")
    x = s.index("\n}", anchor) + 2
    if g64:
        return s[x : s.index("inline constexpr int kKVCacheAppendPrefixHeadDim", x)]
    return s[s.index("template <typename Geometry, typename Metadata", s.index("void kv_cache_append_full_bf16_kernel")) : x]


with tarfile.open(root / "kits" / (kit + ".tgz")) as f:
    def get(name):
        return f.extractfile(name).read().decode().replace("\r\n", "\n")

    tested = get("inc/" + dir_ + "kernel.cuh")
    check(cut(tested) == cut(new), "production device region differs")
    prior = get("candidate.cuh")
    if g64:
        check(
            get("inc/" + dir_ + "packet.cuh") == (repo / ("src/" + dir_ + "packet.cuh")).read_text(),
            "packet code differs",
        )
        old_region = cut(old).strip().replace("kv_cache_append_full_i8_", "prior_i8_")
    else:
        old_region = cut(old).replace("kv_cache_append_full_fp8_", "prior_fp8_").replace(
            "prior_fp8_row", "kv_cache_append_full_fp8_row"
        )
    check(old_region in prior, "stock kernel body differs")
    print(kit, "production and prior kernel bodies match")

rows = list(csv.DictReader((root / "windows.csv").open()))
for arch in ["75", "86", "89", "120a"]:
    matching = [r for r in rows if r["arch"] == arch]
    check(
        Counter(r["comparison"] for r in matching)
        == Counter(candidate=16 if g64 else 10, bypass=16, fallback=16, prior=16, unchanged=52),
        arch,
    )
    for r in matching:
        check(
            r["same_text"] == "1"
            and r["actual_sha256"] == r["reference_sha256"]
            and r["actual_size"] == r["reference_size"] != "0",
            arch, r,
        )
    print("sm_" + arch, len(matching), "matching .text comparisons")
