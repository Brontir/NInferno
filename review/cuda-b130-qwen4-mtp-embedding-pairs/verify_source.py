"""Audit current, new and retained kernels against their Git sources."""

from pathlib import Path
import subprocess as sp
import sys, tarfile, csv
from collections import Counter

repo = Path(sys.argv[1])
root = Path(__file__).parent
commit = "a441c49ca436cce2f08ec9bf0f207c0695065222"
old = "68cdcdda2b3805d026ac5241f9a70832566673aa"
leaf = "src/models/qwen3_5/execution/qwen4_kernels.cu"


def check(ok, *why):
    if not ok:
        raise ValueError(why)


def before(rev):
    return (
        sp.check_output(["git", "-C", str(repo), "show", rev + ":" + leaf])
        .decode()
        .replace("\r\n", "\n")
    )


def group(src):
    return src[
        src.index("constexpr int kQwen4PackStreams") : src.index(
            "} // namespace\n\nvoid qwen4_mtp_pack"
        )
    ]


base = group(before(commit))
text = (repo / leaf).read_text(encoding="utf-8")
active = group(text)
archive = before(old)
archive = archive[
    archive.index("template <int Rounds>") : archive.index(
        "} // namespace", archive.index("template <int Rounds>")
    )
]
for kit in ("stems", "packet6", "final6"):
    with tarfile.open(root / "kits" / (kit + ".tgz")) as f:
        entry = f.extractfile("entry.cuh").read().decode()
        check(base in entry, kit, "stock")
        if kit != "stems":
            check(archive in entry, kit, "retained")
        if kit == "final6":
            main = f.extractfile("main.cu").read().decode()
            check(active in entry, kit, "production")
            check(
                "mtp_pack_pairs(t, sms)" in main
                and "mtp_rows_kernel<R,true><<<dim3(s+2,t)" in "".join(main.split()),
                kit,
            )
            check(
                f.extractfile("run.sh").read().count(b"rdc=false;") == 2,
                kit,
                "whole program",
            )
check("mtp_pack_pairs(T, device_class().sms)" in text, "host schedule")
check(
    "S == kQwen4PackStreams && (H == 2048 || H == 2560) && T > 0 && T <= 256 &&"
    in text,
    "guard",
)
check("kernel<<<dim3(S + (pairs ? 2 : 1), T), 256, 0, stream>>>" in text, "grid")
rows = list(csv.DictReader((root / "windows.csv").open()))
check(
    len({(r["arch"], r["comparison"], r["entry"]) for r in rows}) == 44, "ELF entries"
)
counts = Counter((r["arch"], r["comparison"]) for r in rows)
for arch in ("75", "86", "89", "120a"):
    for pair, n in (("old", 3), ("new", 5), ("fallback", 3)):
        check(counts[arch, pair] == n, arch, pair)
for r in rows:
    check(
        r["same_text"] == "1"
        and r["actual_size"] == r["reference_size"]
        and r["actual_sha256"] == r["reference_sha256"],
        r,
    )
print("Original, retired, production, dispatch and 44 ELF checks agree.")
