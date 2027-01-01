"""Compile the stock, proposed and isolated gpt-oss prompt kernels and compare their raw device text."""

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


def compile_unit(repo, arch):
    with tempfile.TemporaryDirectory() as td:
        folder = Path(td)
        with tarfile.open(root / "kits" / "fixed.tgz") as f:
            for m in f:
                if not m.isfile() or ".." in m.name or Path(m.name).is_absolute():
                    continue
                q = folder / m.name
                q.parent.mkdir(parents=True, exist_ok=True)
                q.write_bytes(f.extractfile(m).read())
        with tarfile.open(root / "kits" / "slab.tgz") as f:
            (folder / "slab.cuh").write_bytes(f.extractfile("bench.cuh").read())
        rel = "ops/softmax_attention/gemma4/kernel.cuh"
        src = folder / "inc" / rel
        old = sp.check_output(["git", "-C", str(repo), "show", commit + ":src/" + rel])
        if src.read_bytes() != old:
            raise ValueError("stock header mismatch")
        src.write_bytes((repo / "src" / rel).read_bytes())
        program = (
            '#define NINFERNO_GEMMA4_FP16_SUMS\n#include "'
            + rel
            + '"\n#include "slab.cuh"\n#include "bench.cuh"\nusing namespace ninferno::ops;\nusing F=void(*)(Gemma4AttentionArgs);\n'
        )
        shapes = []
        for group in (4, 8, 16):
            for coded in (False, True):
                for chain in [False, True] if arch == "120a" else [False]:
                    flags = (
                        "16,64,false," + str(coded).lower() + "," + str(chain).lower()
                    )
                    args = f"Gemma4Geometry<64,{group}>,{flags}"
                    shapes.append((group, int(coded), int(chain)))
                    for name in (
                        "gemma4_attention_fp16_kernel",
                        "candidate",
                        "trim" if coded or chain else "direct",
                    ):
                        if name == "trim" and coded and chain:
                            continue
                        program += f"F {name}_{group}_{coded}_{chain}(){{return {name}<{args}>;}}\n"
        (folder / "words.cu").write_text(program)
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
        if os.name == "nt":
            cmd += ["-Xcompiler=/utf-8,/Zc:preprocessor"]
        sp.run(
            cmd + ["words.cu", "-o", "unit.obj"], cwd=td, check=True, stdout=sys.stderr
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
                r"(gemma4_attention_fp16_kernel|candidate|direct|trim)INS0_14Gemma4GeometryILi64ELi(4|8|16)ELi128EEELi16ELi64ELb0ELb([01])ELb([01])",
                name,
            )
            if m:
                kernels[(int(m[2]), int(m[3]), int(m[4])), m[1]] = data
        return shapes, kernels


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
            "g",
            "coded",
            "chain",
            "reference",
            "actual_size",
            "reference_size",
            "actual_sha256",
            "reference_sha256",
            "same_text",
        ]
    )
    for arch in sys.argv[2:]:
        shapes, kernels = compile_unit(repo, arch)
        for key in shapes:
            g, coded, chain = key
            for ref in (
                ["candidate"]
                if coded and chain
                else ["candidate", "trim" if coded or chain else "direct"]
            ):
                x, y = kernels[key, "gemma4_attention_fp16_kernel"], kernels[key, ref]
                w.writerow(
                    [
                        v,
                        arch,
                        g,
                        coded,
                        chain,
                        ref,
                        len(x),
                        len(y),
                        hashlib.sha256(x).hexdigest(),
                        hashlib.sha256(y).hexdigest(),
                        int(x == y),
                    ]
                )
                if ref == "candidate" and x != y:
                    raise ValueError(key)
    sys.stdout.flush()


if __name__ == "__main__":
    main()
