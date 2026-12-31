#!/usr/bin/env python3
"""Which kernels of two builds differ, instruction by instruction.

    python tools/dev/kernel_code_diff.py OLD NEW [--all]

OLD and NEW are engine binaries or objects of one architecture (their SASS is read with cuobjdump,
no GPU; an engine takes 10 to 20 minutes), or a .pkl this script wrote for one (--save FILE).
Kernels are matched by name, without the parts of it that change with every build (the hash and
the number of an internal symbol). Compared are the instructions' text and order, not the
scheduling bits beside them; addresses the linker fills in are left out.

A difference is not yet a change of the source: nvcc does not give one source the same code every
time. Seen with CUDA 13.4.92 for sm_89 (30 December 2026): five compiles of one moe_gemm_q5.cu
with one command gave two versions of each of two expert kernels, 3 to 2, one version eight
instructions longer; moe_gemm_q6.cu gave a second version once in nine compiles. Two whole
engines differed so in three of 20,473 kernels (#2288). So before looking for a cause in a kernel
the change was not meant to move: compile its file a few times, each time to an object of its own
and with CCACHE_DISABLE=1 (ccache hands back the first result), and see whether both versions
come out.

Exit status: 0 every kernel of OLD is in NEW with the same code, 1 some differ or are gone.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import pickle
import re
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path

# 53_INTERNAL_5253358e_14_moe_gemm_q5_cu_623a1463_10759088: the length, a hash, the file's name
# with its length, a hash and a number. An anonymous namespace (_GLOBAL__N__) has the same form.
_INTERNAL = re.compile(
    r"\d*(_INTERNAL_|_GLOBAL__N__)[0-9a-f]{8}_\d+_(\w+?)_cu_[0-9a-f]{8}(?:_\d+)?")
_STATIC = re.compile(r"__nv_static_\d+__")
_FUNCTION = re.compile(r"^\s*Function : (\S+)")
_INSTRUCTION = re.compile(r"^\s*/\*[0-9a-f]+\*/\s+(.*?)\s*;")
_LINKED = re.compile(r"c\[0x4\]\[[^\]]*\]|`\([^)]*\)")

Kernels = dict[str, collections.Counter]


def stable_name(symbol: str) -> str:
    return _STATIC.sub("__nv_static__", _INTERNAL.sub(r"\1\2_cu_", symbol))


def kernels_of(lines: Iterable[str]) -> Kernels:
    """Every function of a `cuobjdump -sass` listing: its name to the digests of its code (an
    internal function may be there more than once)."""
    out: Kernels = collections.defaultdict(collections.Counter)
    name, code = None, hashlib.md5()

    def close() -> None:
        if name is not None:
            out[name][code.hexdigest()] += 1

    for line in lines:
        if found := _FUNCTION.match(line):
            close()
            name, code = stable_name(found[1]), hashlib.md5()
        elif name is not None and (found := _INSTRUCTION.match(line)):
            code.update((_LINKED.sub("@", found[1]) + "\n").encode())
    close()
    return dict(out)


def read(path: Path) -> Kernels:
    if path.suffix == ".pkl":
        return pickle.loads(path.read_bytes())
    with subprocess.Popen(["cuobjdump", "-sass", str(path)], stdout=subprocess.PIPE, text=True,
                          errors="replace") as listing:
        out = kernels_of(listing.stdout)
    if listing.returncode != 0 or not out:
        sys.exit(f"{path}: cuobjdump read no kernel (exit {listing.returncode})")
    return out


def compare(old: Kernels, new: Kernels) -> dict[str, list[str]]:
    return {
        "same": sorted(n for n in old if n in new and old[n] == new[n]),
        "differ": sorted(n for n in old if n in new and old[n] != new[n]),
        "gone": sorted(n for n in old if n not in new),
        "new": sorted(n for n in new if n not in old),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("old", type=Path)
    parser.add_argument("new", type=Path, nargs="?")
    parser.add_argument("--save", type=Path, metavar="FILE",
                        help="write OLD's kernels to FILE (.pkl) for a later comparison")
    parser.add_argument("--all", action="store_true", help="list the new kernels too")
    args = parser.parse_args()
    if args.new is None and args.save is None:
        parser.error("NEW or --save is needed")
    old = read(args.old)
    if args.save is not None:
        args.save.write_bytes(pickle.dumps(old))
    if args.new is None:
        return 0
    result = compare(old, read(args.new))
    print(", ".join(f"{len(names)} {what}" for what, names in result.items()))
    for what in ("differ", "gone", *(("new",) if args.all else ())):
        for name in result[what]:
            print(f"{what:6} {name}")
    if result["differ"]:
        print("nvcc may give an unchanged source another code: see this script's description")
    return 1 if result["differ"] or result["gone"] else 0


if __name__ == "__main__":
    sys.exit(main())
