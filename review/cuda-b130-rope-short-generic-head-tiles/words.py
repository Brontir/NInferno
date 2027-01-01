"""Compile the stock, proposed and isolated generic R64 kernels and compare their raw device text."""

import sys
import re
import csv
import hashlib
import os
import struct
import subprocess as sp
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


root = Path(__file__).parent.resolve()
commit = "a441c49ca436cce2f08ec9bf0f207c0695065222"


leaf = "src/ops/launcher/rope.cu"


def compile_unit(repo, arch, role):
    with tempfile.TemporaryDirectory() as td:
        folder = Path(td)
        target = folder / "rope.cu"
        if role == "proof":
            with tarfile.open(root / "kits/short.tgz") as archive:
                for m in archive:
                    if not m.isfile() or ".." in m.name or Path(m.name).is_absolute():
                        continue
                    q = folder / m.name
                    q.parent.mkdir(parents=True, exist_ok=True)
                    q.write_bytes(archive.extractfile(m).read())
            target = folder / "main.cu"
        elif role == "new":
            target.write_bytes((repo / leaf).read_bytes())
        else:
            target.write_bytes(
                sp.check_output(["git", "-C", str(repo), "show", commit + ":" + leaf])
            )
            for name in ("rope.cuh", "rope_limits.h"):
                path = folder / "inc/ops/kernel" / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(
                    sp.check_output(
                        [
                            "git",
                            "-C",
                            str(repo),
                            "show",
                            commit + ":src/ops/kernel/" + name,
                        ]
                    )
                )
            f = folder / "inc/ops/launcher/rope.h"
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(
                sp.check_output(
                    [
                        "git",
                        "-C",
                        str(repo),
                        "show",
                        commit + ":src/ops/launcher/rope.h",
                    ]
                )
            )
        p = folder / "inc/core/arch_registry_rows.inc"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes((root / "arch_registry_rows.inc").read_bytes())
        cmd = [
            "nvcc",
            "-O3",
            "-std=c++20",
            "-c",
            "-lineinfo",
            "-DNDEBUG",
            "-Iinc",
            "-arch=sm_" + arch,
            "-DNINFERNO_BUILD_ARCH=" + arch.rstrip("af"),
            "-rdc=false" if arch in ("120a", "121a", "120f") else "-rdc=true",
            "-DNINFERNO_BUILD_ARCH_SPECIFIC"
            if arch in ("120a", "121a", "120f")
            else "-DNINFERNO_WITHOUT_NVFP4",
        ]
        if role != "proof":
            cmd += [
                "-Xptxas",
                "-v",
                "-I" + str(repo / "src"),
                "-I" + str(repo / "include"),
                "-I" + str(repo / "third_party"),
            ]
        if os.name == "nt":
            cmd += [
                "-Xcompiler=/utf-8,/Zc:preprocessor",
                "-DNOMINMAX",
                "-DWIN32_LEAN_AND_MEAN",
            ]
        sp.run(
            cmd + [str(target), "-o", "unit.obj"], cwd=td, check=True, stdout=sys.stderr
        )
        sp.run(
            ["cuobjdump", "-xelf", "all", "unit.obj"],
            cwd=td,
            check=True,
            stdout=sys.stderr,
        )
        (elf,) = folder.glob("*.cubin")
        sections = text_sections(elf)

        kernels = {}
        for name, data in sections.items():
            m = re.search(r"(rope_generic_kernelILb[01]E|rope_r64_kernel)", name)
            if not m:
                continue
            key = m[1]
            if key in kernels:
                raise ValueError([key, name])
            kernels[key] = data
        return kernels


def main():
    repo = Path(sys.argv[1]).resolve()
    v = re.search(
        r"release [^,]+, V([\d.]+)", sp.check_output(["nvcc", "--version"], text=True)
    )[1]
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(
        "nvcc arch comparison entry actual_size reference_size actual_sha256 reference_sha256 same_text".split()
    )
    for arch in sys.argv[2:]:
        old = compile_unit(repo, arch, "old")
        new = compile_unit(repo, arch, "new")
        proof = compile_unit(repo, arch, "proof")
        if len(new) != 3 or len(old) != 2 or len(proof) != 3:
            raise ValueError([list(new), list(old), list(proof)])
        for k in sorted(new):
            pairs = [("new", new[k], proof[k])] if k in proof else []
            if k in old:
                if k in proof:
                    pairs.append(("old", old[k], proof[k]))
                pairs.append(("fallback", new[k], old[k]))
            for label, x, y in pairs:
                w.writerow(
                    [
                        v,
                        arch,
                        label,
                        k,
                        len(x),
                        len(y),
                        hashlib.sha256(x).hexdigest(),
                        hashlib.sha256(y).hexdigest(),
                        int(x == y),
                    ]
                )


if __name__ == "__main__":
    main()
