"""Compare compiled preparation kernels with the two versions of generic_wide.cu."""

import sys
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


def compile_unit(repo, arch, role):
    with tempfile.TemporaryDirectory() as td:
        folder = Path(td)
        target = repo / "src/ops/generic/generic_wide.cu"
        if role == "fleet":
            with tarfile.open(ROOT / "kits/fleet.tgz") as archive:
                for m in archive:
                    if not m.isfile() or ".." in m.name or Path(m.name).is_absolute():
                        continue
                    q = folder / m.name
                    q.parent.mkdir(parents=True, exist_ok=True)
                    q.write_bytes(archive.extractfile(m).read())
            target = folder / "main.cu"
        elif role == "stock":
            member = "inc/ops/generic/generic_wide.cuh"
            q = folder / member
            q.parent.mkdir(parents=True, exist_ok=True)
            with tarfile.open(ROOT / "kits/screen.tgz") as archive:
                q.write_bytes(archive.extractfile(member).read())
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
            "-rdc=" + ("false" if arch == "120a" else "true"),
            "-DNINFERNO_BUILD_ARCH_SPECIFIC"
            if arch == "120a"
            else "-DNINFERNO_WITHOUT_NVFP4",
        ]
        if role != "fleet":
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
        return text_sections(elf)


def prep(s, name):
    out = {}
    for fn, b in s.items():
        if name + "_prepare_kernel" in fn:
            order = int(fn.split("OrderE")[1][0])
            if order in out:
                raise ValueError("duplicate specialization")
            out[order] = b
    if len(out) != 6:
        raise ValueError("missing specialization")
    return out


if __name__ == "__main__":
    ROOT = Path(__file__).parent.resolve()
    repo = Path(sys.argv[1]).resolve()
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(
        [
            "arch",
            "source",
            "order",
            "actual_bytes",
            "kit_bytes",
            "actual_sha256",
            "kit_sha256",
            "same_text",
        ]
    )
    for arch in sys.argv[2:] or ("86", "89", "120a"):
        kit = compile_unit(repo, arch, "fleet")
        for role, fn in [("changed", "wide"), ("stock", "stock")]:
            own = prep(compile_unit(repo, arch, role), "wide")
            other = prep(kit, fn)
            for i in range(6):
                a = own[i]
                b = other[i]
                w.writerow(
                    [
                        arch,
                        role,
                        i,
                        len(a),
                        len(b),
                        hashlib.sha256(a).hexdigest(),
                        hashlib.sha256(b).hexdigest(),
                        int(a == b),
                    ]
                )
                sys.stdout.flush()
