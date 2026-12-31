"""Compile the HC unit before and after the patch and compare device code."""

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
        short = name.removeprefix(".text.")
        if short in result:
            raise ValueError(short)
        result[short] = b[offset : offset + size]
    return result


ARCHES = ("75", "89", "120a")


def compare(folder):
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(
        "sm kernel status before_bytes after_bytes before_sha256 after_sha256 kit_before kit_trial trial_sha256".split()
    )
    for arch in ARCHES:
        x, y = [
            text_sections(folder / (i + arch + ".cubin"))
            for i in ["parent", "production"]
        ]
        proposal = text_sections(folder / ("proposal" + arch + ".cubin"))
        if set(proposal) != set(x):
            raise ValueError("proposal set")
        if set(x) != set(y) or not x:
            raise ValueError("device kernel set")
        q = {} if arch == "75" else text_sections(folder / ("kit" + arch + ".cubin"))
        count = 0
        for k in sorted(x):
            a, b = x[k], y[k]
            final = proposal[k]
            if (b if arch == "89" else a) != final:
                raise ValueError((arch, k, "guard"))
            tested = arch != "75" and re.search(
                r"up_mma_kernelILNS[0-9_]*2hc3FmtE4ELi[1248]ELi4EE", k
            )
            if tested:
                count += 1
                if a not in q.values() or b not in q.values() or a == b:
                    raise ValueError((arch, k, "unequal kernel copies"))
            elif a != b:
                raise ValueError((arch, k, "unexpected code change"))
            w.writerow(
                (
                    arch,
                    k,
                    "changed" if a != final else "same",
                    len(a),
                    len(final),
                    hashlib.sha256(a).hexdigest(),
                    hashlib.sha256(final).hexdigest(),
                    "match" if tested else "",
                    "match" if tested else "",
                    hashlib.sha256(b).hexdigest(),
                )
            )
        if count != (4 if arch != "75" else 0):
            raise ValueError((arch, count))


def build(root):
    D = root / "machine"
    D.mkdir()
    real = root / "real"
    with tarfile.open(Path(__file__).parent / "kits/real.tgz") as a:
        for m in a.getmembers():
            p = real / m.name
            if not m.isfile() or not p.resolve().is_relative_to(real.resolve()):
                raise ValueError(m.name)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(a.extractfile(m).read())
    with tarfile.open(Path(__file__).parent / "kits/confirm.tgz") as a:
        (real / "proposal.cu").write_bytes(a.extractfile("production.cu").read())
    for arch in ARCHES:
        for side in ["parent", "production", "kit", "proposal"]:
            if arch == "75" and side == "kit":
                continue
            if side != "kit":
                (D / "qwen4_hc.cu").write_bytes((real / (side + ".cu")).read_bytes())
            flags = [
                "nvcc",
                "--cubin",
                "-std=c++20",
                "-O3",
                "-DNDEBUG",
                "-lineinfo",
                "-rdc=" + ("false" if arch == "120a" else "true"),
                "-arch=sm_" + arch,
                "-DNINFERNO_BUILD_ARCH=" + arch.rstrip("a"),
                '-DNINFERNO_BUILD_ARCH_LABEL="' + arch + '"',
                "-I../real/inc",
            ]
            if os.name == "nt":
                flags.append("-Xcompiler=/Zc:preprocessor,/utf-8")
            flags.append(
                "-DNINFERNO_BUILD_ARCH_SPECIFIC"
                if arch == "120a"
                else "-DNINFERNO_WITHOUT_NVFP4"
            )
            sp.run(
                [
                    *flags,
                    "../real/main.cu" if side == "kit" else "qwen4_hc.cu",
                    "-o",
                    side + arch + ".cubin",
                ],
                cwd=D,
                stdout=sys.stderr,
                check=True,
            )


if __name__ == "__main__":
    sys.stdout.reconfigure(newline="")
    with tempfile.TemporaryDirectory() as root:
        build(Path(root))
        compare(Path(root) / "machine")
