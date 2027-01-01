"""Compare compiled collection kernels with the two versions of generic_wide.cu."""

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


def compile_unit(repo, arch, role):
    with tempfile.TemporaryDirectory() as td:
        folder = Path(td)
        target = repo / "src/ops/generic/generic_wide.cu"
        if role in ("proof", "guard"):
            with tarfile.open(ROOT / "kits" / (role + ".tgz")) as archive:
                for m in archive:
                    if not m.isfile() or ".." in m.name or Path(m.name).is_absolute():
                        continue
                    q = folder / m.name
                    q.parent.mkdir(parents=True, exist_ok=True)
                    q.write_bytes(archive.extractfile(m).read())
            target = folder / "main.cu"
        elif role == "stock":
            for suffix in (".cu", ".cuh", "_shape.h"):
                name = "ops/generic/generic_wide" + suffix
                q = folder / "inc" / name
                q.parent.mkdir(parents=True, exist_ok=True)
                q.write_bytes(
                    sp.check_output(
                        [
                            "git",
                            "-C",
                            str(repo),
                            "show",
                            "d95532225401be5d3395df3814a50f2bb01847a7:src/" + name,
                        ]
                    )
                )
                if suffix == ".cu":
                    target = q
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
        if role not in ("proof", "guard"):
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


def collectors(sections):
    out = {}
    for fn, b in sections.items():
        m = re.search(
            r"(stock|wide)_collect_kernelILi(32|64|96)E.*ILb([01])EEE(?:Li([123])E)?",
            fn,
        )
        if not m:
            continue
        label, c, gated, groups = m.groups()
        key = (label, int(c), int(gated), int(groups or 0))
        if key in out:
            raise ValueError(fn)
        out[key] = b
    return out


if __name__ == "__main__":
    ROOT = Path(__file__).parent.resolve()
    repo = Path(sys.argv[1]).resolve()
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(
        [
            "arch",
            "reference",
            "kernel",
            "cols",
            "gate",
            "actual_bytes",
            "kit_bytes",
            "actual_sha256",
            "kit_sha256",
            "same_text",
        ]
    )
    ok = True
    for arch in sys.argv[2:] or ("86", "89", "120a"):
        own = collectors(compile_unit(repo, arch, "changed"))
        old = collectors(compile_unit(repo, arch, "stock"))
        for kit in ("proof", "guard"):
            other = collectors(compile_unit(repo, arch, kit))
            for c in (32, 64, 96):
                groups = max(2, c // 32)
                for gate in (0, 1):
                    for role in (
                        ("split", "stock", "guard")
                        if kit == "guard"
                        else ("split", "stock")
                    ):
                        a = (
                            old["wide", c, gate, 0]
                            if role == "stock"
                            else own["wide", c, gate, groups if role == "split" else 1]
                        )
                        b = (
                            other["stock", c, gate, 0]
                            if role == "stock"
                            else other[
                                "wide",
                                c,
                                gate,
                                (groups if role == "split" else 1)
                                if kit == "guard"
                                else 0,
                            ]
                        )

                        w.writerow(
                            [
                                arch,
                                kit,
                                role,
                                c,
                                gate,
                                len(a),
                                len(b),
                                hashlib.sha256(a).hexdigest(),
                                hashlib.sha256(b).hexdigest(),
                                int(a == b),
                            ]
                        )
                        ok &= a == b
            sys.stdout.flush()
    if not ok:
        sys.exit("compiler emitted different device code")
