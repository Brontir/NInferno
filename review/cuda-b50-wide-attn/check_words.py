"""Compare compiled one-byte prompt attention against the real FP16 prompt TU."""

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
        target = repo / "src/ops/softmax_attention/gemma4/fp16_prompt.cu"
        with tarfile.open(ROOT / "kits/proof.tgz") as archive:
            for m in archive:
                if not m.isfile() or ".." in m.name or Path(m.name).is_absolute():
                    continue
                if role != "proof" and m.name != "inc/core/arch_registry_rows.inc":
                    continue
                q = folder / m.name
                q.parent.mkdir(parents=True, exist_ok=True)
                q.write_bytes(archive.extractfile(m).read())
        if role == "proof":
            target = folder / "main.cu"
        elif role == "stock":
            name = "ops/softmax_attention/gemma4/kernel.cuh"
            q = folder / "inc" / name
            q.parent.mkdir(parents=True, exist_ok=True)
            q.write_bytes(
                sp.check_output(
                    [
                        "git",
                        "-C",
                        str(repo),
                        "show",
                        "77c8ee1c0c7380bb5c1905af0936e9491c89e79b:src/" + name,
                    ]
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
            "-rdc=" + ("false" if arch == "120a" else "true"),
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
        dis = sp.check_output(["cuobjdump", "-sass", str(elf)], cwd=td).decode()
        source = {}
        for chunk in dis.split("Function : ")[1:]:
            name = chunk.splitlines()[0].strip()
            source[name] = {
                int(i, 16): v.strip()
                for i, v in re.findall(r"/\*([0-9a-f]{4,6})\*/\s+([^/]+);", chunk)
            }
        return {
            name: (b, source.get(name, {})) for name, b in text_sections(elf).items()
        }


def calls(sections, name):
    out = {}
    for fn, b in sections.items():
        m = re.search(
            name
            + r"_kernelINS0_14Gemma4GeometryILi(\d+)ELi(\d+)ELi128EEELi(\d+)ELi(\d+)ELb0ELb([01])ELb0ELb0E",
            fn,
        )
        if m:
            key = tuple(map(int, m.groups()))
            if key in out:
                raise ValueError(fn)
            out[key] = b
    if not out:
        raise ValueError(name)
    return out


def page_pairs(arch, a, b, sa, sb):
    # cuobjdump in CUDA 13.4 prints the signed spelling without .U32 on IMAD.
    # Require the exact signedness bit at both halves of a complete page-index pair.
    if a == b:
        return 0
    if arch != "120a" or len(a) != len(b):
        return -1
    diff = [i for i in range(len(a)) if a[i] != b[i]]
    if len(diff) % 2:
        return -1
    for i, j in zip(diff[::2], diff[1::2]):
        if i % 16 != 9 or j - i != 16:
            return -1
        if {a[i], b[i]} != {20, 22} or {a[j], b[j]} != {0, 2}:
            return -1
        signed, unsigned = (sa, sb) if a[i] == 20 else (sb, sa)
        shi, add = signed[i - 9], signed[j - 9]
        m = re.fullmatch(r"(@!?P\d+\s+)?SHF\.R\.S32\.HI (R\d+), RZ, 0x6, R\d+", shi)
        if not m or not re.fullmatch(
            (m[1] or "") + r"IMAD\.WIDE R\d+, " + m[2] + r", 0x4, R\d+", add
        ):
            return -1
        if unsigned[i - 9] != shi.replace(".S32.", ".U32.") or unsigned[
            j - 9
        ] != add.replace(".WIDE ", ".WIDE.U32 "):
            return -1
    return len(diff) // 2


if __name__ == "__main__":
    ROOT = Path(__file__).parent.resolve()
    repo = Path(sys.argv[1]).resolve()
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(
        [
            "arch",
            "reference",
            "kernel",
            "d",
            "g",
            "wr",
            "bc",
            "one",
            "actual_bytes",
            "kit_bytes",
            "actual_sha256",
            "kit_sha256",
            "same_text",
            "page_pairs",
        ]
    )
    ok = True
    for arch in sys.argv[2:]:
        kit = compile_unit(repo, arch, "proof")
        arm = "both"
        actual = {}
        for role in ("stock", arm):
            actual[role] = calls(
                compile_unit(repo, arch, role), "gemma4_attention_fp16"
            )
        for role in ("stock", arm, "bf16", "narrow"):
            if role in ("bf16", "narrow"):
                ref = "stock"
                sample = {
                    k: v
                    for k, v in actual["stock"].items()
                    if (k[-1] == 0 if role == "bf16" else k[-1] == 1 and k[3] == 32)
                }
            else:
                ref = "proof"
                sample = calls(kit, role)
            for k, (b, sb) in sorted(sample.items()):
                if ref == "proof" and role == arm and k[3] != 64:
                    continue
                a, sa = actual[arm if ref == "stock" else role][k]
                pairs = page_pairs(arch, a, b, sa, sb)
                w.writerow(
                    [
                        arch,
                        ref,
                        role,
                        *k,
                        len(a),
                        len(b),
                        hashlib.sha256(a).hexdigest(),
                        hashlib.sha256(b).hexdigest(),
                        int(a == b),
                        pairs,
                    ]
                )
                ok &= pairs >= 0
            sys.stdout.flush()
    if not ok:
        sys.exit("compiler emitted different device code")
