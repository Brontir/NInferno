"""Verify three versions of each complete IQ3_XXS CUDA TU.

Run from a checkout with the proposed patch applied. Pass the extracted
gconfirm directory. The checkout needs e06a7eb41 in its local Git history.
No requests to external services. CUDA 13.4 sm_89 was used for the audit.
"""
import argparse
import hashlib
from pathlib import Path
import re
import subprocess
import tempfile


def image(cubin):
    dump = subprocess.check_output(["cuobjdump", "-sass", cubin], text=True)
    symbols = {}
    for part in dump.split("Function : ")[1:]:
        name = part.splitlines()[0].strip()
        words = re.findall(r"/\* (0x[\da-fA-F]{16}) \*/", part)
        assert words and not len(words) % 2, name
        assert name not in symbols, name
        symbols[name] = len(words) // 2, hashlib.sha256("".join(words).encode()).hexdigest()
    assert symbols
    return symbols


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gconfirm", type=Path)
    parser.add_argument("--arch", default="89")
    parser.add_argument("--base", default="e06a7eb413ef508b02b7e936b4c0b983e7126a16")
    args = parser.parse_args()
    num = args.arch.rstrip("a")
    name = "ops/moe/moe_iq3_down.cuh"
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        before = work / "stock" / name
        before.parent.mkdir(parents=True)
        before.write_bytes(subprocess.check_output(["git", "show", args.base + ":src/" + name]))
        for source in ["moe_gemm_ggml_iq3xxs_frag.cu", "moe_gemm_ggml_iq3xxs.cu"]:
            tables = []
            for prefix in [work / "stock", args.gconfirm / "src", Path("src")]:
                cmd = [
                    "nvcc", "-std=c++20", "-O3", "-DNDEBUG", "-arch=sm_" + args.arch,
                    "-DNINFERNO_BUILD_ARCH=" + num,
                    '-DNINFERNO_BUILD_ARCH_LABEL="' + args.arch + '"',
                    "-I" + str(prefix), "-Iinclude", "-Isrc",
                    "-I" + str(args.gconfirm / "generated"), "-rdc=true", "-cubin",
                ]
                if int(num) < 100:
                    cmd += ["-DNINFERNO_WITHOUT_NVFP4"]
                if num != args.arch:
                    cmd += ["-DNINFERNO_BUILD_ARCH_SPECIFIC"]
                cubin = work / (str(len(tables)) + ".cubin")
                subprocess.run(cmd + [Path("src/ops/moe") / source, "-o", cubin], check=True)
                tables.append(image(cubin))
            a, b, c = tables
            assert len(a) + 2 == len(b) == len(c)
            for k, v in a.items():
                assert b[k] == c[k] == v, k
            for k in c.keys() - a.keys():
                match = next(x for x in b.keys() - a.keys() if b[x] == c[k])
                print(source, k, c[k], "matches", match)
            print(source, "unchanged stock functions:", len(a))


if __name__ == "__main__":
    main()
