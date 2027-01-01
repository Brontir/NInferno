"""Compile the stock, proposed and isolated NemoChonk wide residual kernels and compare their raw device text."""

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
commit = "1bf0bcb3b77d16a51881295dd3e3df34e5a9bb14"


def compile_unit(repo, arch, role):
    with tempfile.TemporaryDirectory() as td:
        folder = Path(td)
        with tarfile.open(root / "kits/proof.tgz") as archive:
            for m in archive:
                if not m.isfile() or ".." in m.name or Path(m.name).is_absolute():
                    continue
                if role != "proof" and m.name != "inc/core/arch_registry_rows.inc":
                    continue
                q = folder / m.name
                q.parent.mkdir(parents=True, exist_ok=True)
                q.write_bytes(archive.extractfile(m).read())
        source = "src/models/nemotron_h/pass_nemochonk.cu"
        if role == "proof":
            target = folder / "main.cu"
        else:
            target = folder / "pass_nemochonk.cu"
            source_data = (
                (repo / source).read_bytes()
                if role == "new"
                else sp.check_output(
                    ["git", "-C", str(repo), "show", commit + ":" + source]
                )
            )
            target.write_bytes(source_data)
        cmd = [
            "nvcc",
            "-O3",
            "-std=c++20",
            "-c",
            "-lineinfo",
            "-DNDEBUG",
            "-Iinc",
            "-arch=sm_" + arch,
            "-DNINFERNO_BUILD_ARCH=" + arch.rstrip("a"),
            "-rdc=false",
            "-DNINFERNO_BUILD_ARCH_SPECIFIC"
            if arch == "120a"
            else "-DNINFERNO_WITHOUT_NVFP4",
        ]
        if role != "proof":
            cmd += [
                "-I" + str(repo / "src"),
                "-I" + str(repo / "include"),
                "-I" + str(repo / "third_party"),
            ]
        if os.name == "nt":
            cmd += ["-Xcompiler=/utf-8,/Zc:preprocessor"]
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
            m = re.search(
                r"wide_(step|fast)_kernelILi(\d+)ELb([01])ELb([01])ELb([01])EE", name
            )
            if m:
                kernels[int(m[2]), int(m[3]), int(m[4]), int(m[5]), m[1] == "fast"] = (
                    data
                )
        return kernels


def main():
    repo = Path(sys.argv[1]).resolve()
    v = re.search(
        r"release [^,]+, V([\d.]+)", sp.check_output(["nvcc", "--version"], text=True)
    )[1]
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(
        "nvcc arch per special write pair comparison actual_size reference_size actual_sha256 reference_sha256 same_text".split()
    )
    for arch in sys.argv[2:]:
        old = compile_unit(repo, arch, "old")
        new = compile_unit(repo, arch, "new")
        proof = compile_unit(repo, arch, "proof")
        if set(old) != set(new) or len(old) != 9 or len(proof) != 9:
            raise ValueError([list(old), list(new), list(proof)])
        for k in sorted(old):
            p, s, a, b, _ = k
            pairs = []
            if not (s and a):
                pairs.append(("fallback", new[k], old[k]))
            if k in proof:
                pairs.append(("stock", old[k], proof[k]))
            if k[:-1] + (True,) in proof:
                pairs.append(("candidate", new[k], proof[k[:-1] + (True,)]))
            for label, x, y in pairs:
                w.writerow(
                    [
                        v,
                        arch,
                        p,
                        s,
                        a,
                        b,
                        label,
                        len(x),
                        len(y),
                        hashlib.sha256(x).hexdigest(),
                        hashlib.sha256(y).hexdigest(),
                        int(x == y),
                    ]
                )


if __name__ == "__main__":
    main()
