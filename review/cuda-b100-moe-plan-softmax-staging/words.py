"""Compile the stock, proposed and isolated Qwen3.8 short softmax planner kernels and compare their raw device text."""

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
commit = "08eec7f8c2bae2b243afe611da81c1752c3908ae"


def compile_unit(repo, arch, role, stem="moe_route", kit="nostep"):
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
            m = re.search(r"([a-zA-Z_]+_kernel)(I.+?)?E(?:v|N)", name)
            if not m:
                continue
            base = m[1].replace("proposed_wide_kernel", "select_plan_wide_kernel")
            args = m[2] or ""
            if base == "select_plan_wide_kernel":
                tp = re.findall(r"L[bi](\d+)E", args)
                # The prior bool Prepared maps to zero or the whole CTA on BF16.
                if "__nv_bfloat16" in args and tp[2] == "1":
                    tp[2] = tp[0]
                args = "-".join(tp) + ("_bf16" if "__nv_bfloat16" in args else "")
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
        # The producer includes the selector header, so check both its versions.
        producer = (
            compile_unit(repo, arch, "old", "moe_router_simt")
            if arch in ("120a", "121a", "120f")
            else {}
        )
        producer = {
            k: v
            for k, v in producer.items()
            if k.startswith("router_simt_kernel_") and "ELi0ELb1ELi0EE" in k
        }
        old.update(producer)
        if producer:
            actual = compile_unit(repo, arch, "new", "moe_router_simt")
            new.update({k: v for k, v in actual.items() if k in producer})
        proof = (
            compile_unit(repo, arch, "proof")
            if arch in ("120a", "121a", "120f")
            else {}
        )
        if (
            not set(old) <= set(new)
            or len(new) - len(old) != 4 * int(arch in ("120a", "121a", "120f"))
            or len(proof) != (13 if arch in ("120a", "121a", "120f") else 0)
        ):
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
