"""Compile the stock, proposed and isolated D256 RMSNorm + RoPE kernels and compare their raw device text."""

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
commit = "0610e00960f010cf2fc50bee7f644f5ae95dd694"


def compile_unit(repo, arch, role, stem="launch", kit="bound"):
    with tempfile.TemporaryDirectory() as td:
        folder = Path(td)
        with tarfile.open(root / "kits" / (kit + ".tgz")) as archive:
            for m in archive:
                if not m.isfile() or ".." in m.name or Path(m.name).is_absolute():
                    continue
                if role != "proof" and m.name != "inc/core/arch_registry_rows.inc":
                    continue
                q = folder / m.name
                q.parent.mkdir(parents=True, exist_ok=True)
                q.write_bytes(archive.extractfile(m).read())
        p = folder / "inc/core/arch_registry_rows.inc"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes((root / "arch_registry_rows.inc").read_bytes())
        source = "src/ops/rmsnorm_rope/" + stem + ".cu"
        if role == "proof":
            target = folder / "main.cu"
        else:
            target = folder / (stem + ".cu")
            source_data = (
                (repo / source).read_bytes()
                if role == "new"
                else sp.check_output(
                    ["git", "-C", str(repo), "show", commit + ":" + source]
                )
            )
            target.write_bytes(source_data)
            if role == "old":
                for h in ["ops/rmsnorm_rope/kernel.cuh", "ops/rmsnorm_rope/launch.h"]:
                    dst = folder / "inc" / h
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_bytes(
                        sp.check_output(
                            ["git", "-C", str(repo), "show", commit + ":src/" + h]
                        )
                    )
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
            m = re.search(
                r"(rmsnorm_rope_d(?:128|256_text)_kernel|prior_kernel)I((?:Li\d+E)+)EEv",
                name,
            )
            if not m:
                continue
            base = m[1]
            args = re.findall(r"Li(\d+)E", m[2])
            if len(args) == 3:
                args.append("1")
            key = base + "_" + "_".join(args)
            if key in kernels and data == kernels[key]:
                continue
            if key in kernels:
                raise ValueError((key, name))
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
        if not set(old) <= set(new) or len(new) - len(old) != 5:
            raise ValueError([sorted(set(old) ^ set(new)), list(proof)])
        if any(k not in proof for k in new if k.startswith("rmsnorm_rope_d256")):
            raise ValueError(("missing", list(proof)))
        for k in sorted(new):
            pairs = []
            if k in old:
                pairs.append(("fallback", new[k], old[k]))
            if k in old and k.startswith("rmsnorm_rope_d256"):
                pairs.append(
                    (
                        "prior",
                        old[k],
                        proof[
                            k.replace("rmsnorm_rope_d256_text_kernel", "prior_kernel")
                        ],
                    )
                )
            if k in proof and k not in old:
                pairs.append(("stock" if k in old else "candidate", new[k], proof[k]))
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
