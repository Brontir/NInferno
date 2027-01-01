"""Compile the Q4_K ring unit before and after the patch and compare device code."""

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


def build(kit, arch, base=False):
    with tempfile.TemporaryDirectory() as td:
        folder = Path(td)
        target = folder / "generic_ring_q4k.cu"
        target.write_bytes((ROOT / target.name).read_bytes())
        with tarfile.open(ROOT / "kits" / (kit + ".tgz")) as t:
            for m in t.getmembers():
                if not m.isfile() or not m.name.startswith("inc/") or ".." in m.name:
                    continue
                p = folder / m.name
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(t.extractfile(m).read())
        if base:
            member = "inc/ops/generic/generic_ring_quantize.cuh"
            with tarfile.open(ROOT / "kits" / "zoom.tgz") as t:
                (folder / member).write_bytes(t.extractfile(member).read())
        flags = [
            "nvcc",
            "-c",
            "-std=c++20",
            "-O3",
            "-DNDEBUG",
            "-lineinfo",
            "-rdc=" + ("false" if arch == "120a" else "true"),
            "-arch=sm_" + arch,
            "-DNINFERNO_BUILD_ARCH=" + arch.rstrip("a"),
            "-Iinc",
            "-DNINFERNO_BUILD_ARCH_SPECIFIC"
            if arch == "120a"
            else "-DNINFERNO_WITHOUT_NVFP4",
        ]
        if os.name == "nt":
            # Preinclude the geometry before Windows headers define "small".
            flags.extend(
                [
                    "-Xcompiler=/Zc:preprocessor,/utf-8",
                    "-include",
                    "ops/generic/generic_ring_shape.h",
                ]
            )
        sp.run(flags + [target.name, "-o", "unit.obj"], cwd=folder, check=True)
        sp.run(["cuobjdump", "-xelf", "all", "unit.obj"], cwd=folder, check=True)
        (elf,) = folder.glob("*.cubin")
        return text_sections(elf)


ROOT = Path(__file__).resolve().parent
if __name__ == "__main__":
    for arch in ["89", "120a"]:
        before = build("projection", arch, base=True)
        after = build("projection", arch)
        common = set(before) & set(after)
        changed = set(before) ^ set(after)
        print(arch, "added or removed", len(changed))
        for name in sorted(changed):
            print(name)
        if (
            any(
                "ring_quantize_exact_kernel" not in name
                and name != "__cuda_reduxsync_u32_max"
                for name in changed
            )
            or not common
        ):
            raise ValueError((arch, "unexpected kernels"))
        diff = [k for k in common if before[k] != after[k]]
        extra = diff
        print(
            arch,
            len(common),
            len(diff),
            "changed sections",
            len(extra),
            "unintended",
            flush=True,
        )
        for k in extra[:6]:
            print(k, flush=True)
        with open("rebuilt" + arch + ".csv", "w", encoding="utf-8", newline="") as f:
            out = csv.writer(f, lineterminator="\n")
            out.writerow(("kernel", "old", "new"))
            for k in sorted(set(before) | set(after)):
                out.writerow(
                    (
                        k,
                        *[
                            hashlib.sha256(d[k]).hexdigest() if k in d else ""
                            for d in (before, after)
                        ],
                    )
                )
