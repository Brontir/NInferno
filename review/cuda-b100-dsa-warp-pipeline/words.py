"""Compile the stock, proposed and isolated NemoChonk sparse attention kernels and compare their raw device text."""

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
commit = "67c01e1615794364271e4882c80ebf664e36d1f8"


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
        source = "src/ops/dsa/dsa.cu"
        if role == "proof":
            target = folder / "main.cu"
        else:
            target = folder / "dsa.cu"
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
            "-rdc=false" if arch == "120a" else "-rdc=true",
            "-DNINFERNO_BUILD_ARCH_SPECIFIC"
            if arch == "120a"
            else "-DNINFERNO_WITHOUT_NVFP4",
        ]
        if role != "proof":
            cmd += ["-I" + str(repo / "src"), "-I" + str(repo / "include")]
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
                r"(previous_kernel|sparse_attention_kernel)ILb([01])ELb([01])EE", name
            )
            if m:
                kernels[int(m[2]), int(m[3]), m[1] == "previous_kernel"] = data
        return kernels


def main():
    repo = Path(sys.argv[1]).resolve()
    v = re.search(
        r"release [^,]+, V([\d.]+)", sp.check_output(["nvcc", "--version"], text=True)
    )[1]
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(
        [
            "nvcc",
            "arch",
            "coded",
            "full_rows",
            "pair",
            "actual_size",
            "reference_size",
            "actual_sha256",
            "reference_sha256",
            "same_text",
        ]
    )
    for arch in sys.argv[2:]:
        old = compile_unit(repo, arch, "old")
        new = compile_unit(repo, arch, "new")
        proof = compile_unit(repo, arch, "proof") if arch != "75" else None
        if set(old) != set(new) or len(old) != 4:
            raise ValueError((list(old), list(new)))
        for k in sorted(old):
            fp, full, _ = k
            pairs = []
            if proof and not fp:
                pairs.extend(
                    [
                        ("old-to-proof", old[k], proof[fp, full, True]),
                        ("new-to-proof", new[k], proof[fp, full, False]),
                    ]
                )
            if fp or arch == "75":
                pairs.append(("fallback", old[k], new[k]))
            for label, x, y in pairs:
                w.writerow(
                    [
                        v,
                        arch,
                        fp,
                        full,
                        label,
                        len(x),
                        len(y),
                        hashlib.sha256(x).hexdigest(),
                        hashlib.sha256(y).hexdigest(),
                        int(x == y),
                    ]
                )
    sys.stdout.flush()


if __name__ == "__main__":
    main()
