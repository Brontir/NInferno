"""Compile the stock, proposed and isolated INT8 prompt kernels and compare their raw device text."""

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
commit = "063365870997784c8288a427198f150f3dac0217"



leaf = "ops/softmax_attention/dense/causal_cache/int8/"
def compile_unit(repo, arch, role):
    with tempfile.TemporaryDirectory() as td:
        folder = Path(td)
        target = folder / "prompt_launch.cu"
        if role == "proof":
            with tarfile.open(root / "kits/proof.tgz") as archive:
                for m in archive:
                    if not m.isfile() or ".." in m.name or Path(m.name).is_absolute():
                        continue
                    q = folder / m.name
                    q.parent.mkdir(parents=True, exist_ok=True)
                    q.write_bytes(archive.extractfile(m).read())
            target = folder / "main.cu"
            # Avoid NVCC on Windows lowering a braced int argument
            # containing std::max to a bare int in this host-only fixture.
            target.write_bytes(target.read_bytes().replace(
                b"mode==2?std::max(1,w-3):w", b"mode==2 && w>3?w-3:w"))
        else:
            target.write_bytes((repo / "src" / leaf / "prompt_launch.cu").read_bytes())
            if role == "old":
                tmp = folder / "src" / leaf / "prompt_codec.cuh"
                tmp.parent.mkdir(parents=True,exist_ok=True)
                tmp.write_bytes(sp.check_output(["git","-C",str(repo),"show",
                    commit+":src/"+leaf+"prompt_codec.cuh"]))
        p = folder / "generated/core/arch_registry_rows.inc"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes((root / "arch_registry_rows.inc").read_bytes())
        cmd = [
            "nvcc",
            "-O3",
            "-std=c++20",
            "-c",
            "-lineinfo",
            "-DNDEBUG",
            "-Isrc", "-Igenerated", "-Iinclude",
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

            m = re.search(r"causal_prompt_kernel.*CausalPromptShapeINS1_\d+([A-Za-z0-9]+)ELi(4|8)ELi\d+ELb\dEEENS1_14CausalGeometryILi256ELi(\d+)ELi(\d+)E", name)
            if not m: continue
            key = tuple(m.groups())
            if key in kernels and data != kernels[key]:raise ValueError((key, name))
            kernels[key] = data
        return kernels


def main():
    repo = Path(sys.argv[1]).resolve()
    v = re.search(r"release [^,]+, V([\d.]+)", sp.check_output(["nvcc", "--version"], text=True))[1]
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow("nvcc arch comparison warps hq hkv actual_size reference_size actual_sha256 reference_sha256 same_text".split())
    for arch in sys.argv[2:]:
        old = compile_unit(repo, arch, "old")
        new = compile_unit(repo, arch, "new")
        proof = compile_unit(repo, arch, "proof")
        if len(new)!=8 or len(old)!=8 or len(proof)!=24:
            raise ValueError([list(new), list(old), list(proof)])
        for k in sorted(new):
            _,warps,q,kv=k
            pairs=[("new",new[k],proof[k]),
                   ("prior",old[k],proof[("StockCodec",warps,q,kv)])]
            if warps=="8":pairs.append(("sweep",new[k],old[k]))
            for label,x,y in pairs:
                w.writerow([v,arch,label,warps,q,kv,len(x),len(y),hashlib.sha256(x).hexdigest(),
                    hashlib.sha256(y).hexdigest(),int(x==y)])

if __name__=="__main__": main()
