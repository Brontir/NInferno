"""Compile the stock, proposed and isolated NemoChonk projected planner kernels and compare their raw device text."""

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


def compile_unit(repo, arch, role, stem="moe_route"):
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
        source = "src/ops/moe/" + stem + ".cu"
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
                for h in ["ops/moe/moe_route.cuh", "ops/moe/moe_internal.h"]:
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
            "-DNINFERNO_BUILD_ARCH=" + arch.rstrip("a"),
            "-rdc=false" if arch == "120a" else "-rdc=true",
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
            m = re.search(r"([a-zA-Z_]+_kernel)(I.+?)?E(?:v|N)", name)
            if not m:
                continue
            base = m[1].replace("proposed_wide_kernel", "select_plan_wide_kernel")
            args = m[2] or ""
            if base == "select_plan_wide_kernel":
                tp = re.findall(r"L[bi](\d+)E", args)
                if "__nv_bfloat16" not in args:
                    tp = tp[:2]
                args = "-".join(tp)
            key = base + "_" + args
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
        old.update(compile_unit(repo, arch, "old", "moe_router_simt"))
        new.update(compile_unit(repo, arch, "new", "moe_router_simt"))
        proof = compile_unit(repo, arch, "proof")
        if not set(old) <= set(new) or len(new) - len(old) != 3 or len(proof) != 6:
            raise ValueError([sorted(set(old) ^ set(new)), list(proof)])
        for k in sorted(new):
            pairs = []
            if k in old:
                pairs.append(("fallback", new[k], old[k]))
            if k in proof:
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
