"""Compile the complete indexer before and after the patch and compare device code."""

import csv
import hashlib
import os
import re
import struct
import subprocess as sp
import sys
import tarfile
import tempfile
from pathlib import Path

COMMIT = "4df80a0189d3b2bf43e27f357f31ba380862202e"
SOURCE = "src/ops/qwen4_qsa/index.cu"


def text_sections(path):
    b = path.read_bytes()
    if b[:6] != b"\x7fELF\x02\x01":
        raise ValueError(path)
    offset = struct.unpack_from("<Q", b, 40)[0]
    stride, n, si = struct.unpack_from("<HHH", b, 58)
    sec = [struct.unpack_from("<IIQQQQIIQQ", b, offset + i * stride) for i in range(n)]
    st = sec[si]
    names = b[st[4] : st[4] + st[5]]
    result = {}
    for idx, _, _, _, offset, size, *_ in sec:
        name = names[idx : names.index(b"\0", idx)].decode()
        if not name.startswith(".text."):
            continue
        short = name.split("qsa_", 1)[-1]
        if "qsa_" not in name:
            short = name.removeprefix(".text.")
        # The new final template boolean marks register-only dispatch.
        # A and B have equivalent legacy kernels despite different mangled names.
        m = re.match(r"select_kernelILi(\d+)ELb([01])E(?:Lb([01])E)?E", short)
        if m:
            stripe = int(m[1])
            mode = "register" if stripe == 16 and m[3] == "1" else "standard"
            short = f"select_{stripe}_ties_{m[2]}_{mode}"
        if short in result:
            raise ValueError(short)
        result[short] = b[offset : offset + size]
    return result


def compare(folder):
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(
        "sm kernel status before_bytes after_bytes before_sha256 after_sha256".split()
    )
    for arch in ["75", "89", "120a"]:
        old, new = (
            text_sections(folder / (side + arch + ".cubin"))
            for side in ("before", "after")
        )
        if not any(k.startswith("select_16_ties_0_standard") for k in old):
            raise ValueError(arch)
        for k in sorted(set(old) | set(new)):
            if k not in new:
                raise ValueError(k)
            unchanged = (
                arch == "75"
                or not k.startswith("select_")
                or k == "select_16_ties_0_standard"
            )
            if unchanged and old.get(k) != new[k]:
                raise ValueError((arch, k, "unexpected change"))
            status = (
                "added" if k not in old else "same" if old[k] == new[k] else "changed"
            )
            w.writerow(
                [
                    arch,
                    k,
                    status,
                    len(old.get(k, b"")),
                    len(new[k]),
                    hashlib.sha256(old[k]).hexdigest() if k in old else "",
                    hashlib.sha256(new[k]).hexdigest(),
                ]
            )


def build(folder):
    repo = Path(sys.argv[1]).resolve()
    old = sp.check_output(["git", "show", COMMIT + ":" + SOURCE], cwd=repo)
    with tarfile.open(Path(__file__).parent / "kits/proof.tgz") as a:
        data = a.extractfile(SOURCE).read()
        for m in a.getmembers():
            if m.name.startswith(("include/", "src/", "generated/")) and m.isfile():
                f = folder / m.name
                if not f.resolve().is_relative_to(folder.resolve()):
                    raise ValueError(f)
                f.parent.mkdir(exist_ok=True, parents=True)
                f.write_bytes(a.extractfile(m).read())
    for arch in ["75", "89", "120a"]:
        for side, source in [("before", old), ("after", data)]:
            (folder / "index.cu").write_bytes(source)
            args = [
                "nvcc",
                "--cubin",
                "-std=c++20",
                "-O3",
                "-DNDEBUG",
                "-lineinfo",
                "-rdc=false",
                "-arch=sm_" + arch,
                "-DNINFERNO_BUILD_ARCH=" + arch.rstrip("a"),
                '-DNINFERNO_BUILD_ARCH_LABEL="' + arch + '"',
                "-Iinclude",
                "-Isrc",
                "-Igenerated",
            ]
            if os.name == "nt":
                args.append("-Xcompiler=/Zc:preprocessor")
            args.append(
                "-DNINFERNO_BUILD_ARCH_SPECIFIC"
                if arch == "120a"
                else "-DNINFERNO_WITHOUT_NVFP4"
            )
            sp.run(
                [*args, "index.cu", "-o", side + arch + ".cubin"],
                cwd=folder,
                stdout=sys.stderr,
                check=True,
            )


if __name__ == "__main__":
    sys.stdout.reconfigure(newline="")
    with tempfile.TemporaryDirectory() as d:
        build(Path(d))
        compare(Path(d))
