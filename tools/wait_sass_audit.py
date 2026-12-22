"""SASS audit of the kernels that wait inside: the load that waits still stands in its loop.

    python tools/wait_sass_audit.py --build BUILD --source SOURCE [--list]
    python tools/wait_sass_audit.py --objects OBJ... --waits FILE [--expect KERNEL...]

A kernel that polls a word another CTA or the host writes has to load it with a strong load
(ld.relaxed.gpu and up, or volatile). A weak one (ld.global, ld.global.cg, __ldcg) lets ptxas take
every look for the same: it keeps the first, drops the loop, and the kernel goes on with whatever
the word held. nvcc 13.4 did so to the partial sums of the int8 ring tile on every architecture.
Comparing outputs does not find it: on an idle board the word nearly always comes before the look.
So this reads the machine code.

A load waits when a branch that depends on the loaded value itself (integer compares and logic, no
floating-point arithmetic on it) leads back to a load of the same kind. tools/cta_waits.txt lists
the kernels that wait. Every listed kernel must be there: a rename must not end the audit.

The audited objects are the listed sources' in a build. Needs cuobjdump (CUDA toolkit); exits 77
(skipped) without it or without built objects.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import re
import sys

import pdl_sass_audit as sass

PREDICATE = re.compile(r"U?P\d+")
REGISTER = re.compile(r"(U?R)(\d+)")
# What takes a loaded value further unchanged in meaning: compares, logic, moves, integer sums.
# Arithmetic on it as a number ends the search: an epilogue may branch on a sum.
CARRIES = re.compile(r"^U?(ISETP|PSETP|PLOP3|LOP3|MOV|IMAD|SEL|VOTE|VOTEU|IADD\d?|VIADD|SHF|R2UR|"
                     r"P2R|R2P|CS2R|LEA|IMNMX|VIMNMX)")


@dataclass(frozen=True)
class Wait:
    """A line of the waits file: in `source` (under src/), every kernel whose name `kernel`
    matches polls with the loads `load` matches: each of them waits, or one at least."""

    source: str
    kernel: re.Pattern
    load: re.Pattern
    each: bool
    arch: int  # the least architecture that has the kernel


def read_waits(path: Path) -> list[Wait]:
    waits = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        source, kernel, load, how, arch = line.split()
        if how not in ("each", "one"):
            raise ValueError(f"{path}: '{how}' is neither each nor one")
        waits.append(Wait(source, re.compile(kernel), re.compile(load), how == "each",
                          int(arch.removeprefix("sm_"))))
    return waits


def names(text: str) -> set[str]:
    """The registers and predicates an operand list names (a .64 register names its pair)."""
    return sass.registers(text) | set(re.findall(r"\bU?P\d+\b", text))


def split(opcode: str, operands: str) -> tuple[set[str], set[str]]:
    """What an instruction writes and what it reads: the first operand, with the predicate that may
    follow it, against the rest. Stores and branches write nothing."""
    parts = [p.strip() for p in operands.split(",")]
    if opcode.startswith(("ST", "BRA", "JMP", "BRX", "EXIT", "RET", "BAR", "MEMBAR", "RED")):
        return set(), names(operands)
    written, taken = set(), 1
    if (first := REGISTER.match(parts[0])) is not None:
        width = 4 if ".128" in opcode else 2 if ".64" in opcode or ".WIDE" in opcode else 1
        written = {first.group(1) + str(int(first.group(2)) + i) for i in range(width)}
    elif PREDICATE.fullmatch(parts[0]):
        written = {parts[0]}
    if len(parts) > 1 and re.fullmatch(r"U?P(\d+|T)|U?RZ", parts[1]):
        written |= {parts[1]} & set(PREDICATE.findall(parts[1]))
        taken = 2
    return written, names(",".join(parts[taken:]))


def reached(succs: list[list[int]], start: int) -> set[int]:
    seen, stack = set(), [start]
    while stack:
        i = stack.pop()
        if i not in seen:
            seen.add(i)
            stack.extend(succs[i])
    return seen


def waits(body: list, succs: list[list[int]], load: int, kind: set[int]) -> bool:
    """Whether a branch fed by the value of the load at `load` leads back to a load of `kind`."""
    _, opcode, operands, _ = body[load]
    held, _ = split(opcode, operands)
    seen: set[tuple[int, str]] = set()
    work = [(n, name) for n in succs[load] for name in held]
    while work:
        i, name = work.pop()
        if (i, name) in seen:
            continue
        seen.add((i, name))
        _, opcode, operands, guard = body[i]
        written, read = split(opcode, operands)
        if name in read or name in names(guard):
            if opcode.startswith(("BRA", "JMP")):
                if any(reached(succs, n) & kind for n in succs[i]):
                    return True
            elif CARRIES.match(opcode):
                work.extend((n, w) for n in succs[i] for w in written)
        if name not in written or guard:
            work.extend((n, name) for n in succs[i])
    return False


def audit_kernel(body: list, wait: Wait) -> tuple[int, int]:
    """(the loads of the wait's kind in a kernel, how many of them wait)."""
    kind = {i for i, (_, opcode, _, _) in enumerate(body) if wait.load.match(opcode)}
    succs = sass.successors(body)
    return len(kind), sum(waits(body, succs, i, kind) for i in kind)


def audit(listing: str, wait: Wait, show: bool, where: str) -> tuple[int, list[str]]:
    """(the kernels of a disassembly that `wait` names and that poll, those that do not wait)."""
    functions = {m: body for m, body in sass.parse(listing).items() if body}
    readable = sass.demangle_all(list(functions))
    kernels, broken = 0, []
    for mangled, body in functions.items():
        key = sass.kernel_key(mangled, readable)
        if not wait.kernel.search(key):
            continue
        loads, waiting = audit_kernel(body, wait)
        kernels += loads > 0
        if show:
            print(f"{key}  {waiting} of {loads} loads wait   [{where}]")
        if loads > 0 and (waiting < loads if wait.each else waiting == 0):
            broken.append(key)
            print(f"VIOLATION {where}: {key}: {loads - waiting} of {loads} loads look once at a "
                  "word another CTA or the host writes: the loop around them is gone (a weak load?)")
    return kernels, broken


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--objects", type=Path, nargs="*", help="audit these against every line")
    parser.add_argument("--waits", type=Path, default=Path(__file__).with_name("cta_waits.txt"))
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--expect", nargs="*", help="self-test: exactly these kernels do not wait")
    parser.add_argument("--cuobjdump", default="cuobjdump")
    args = parser.parse_args()
    sass.CUOBJDUMP = sass.find_cuobjdump(args.cuobjdump)
    if sass.CUOBJDUMP is None:
        print("wait audit: cuobjdump not found; skipped")
        return 77
    listings: dict[Path, str] = {}
    kernels, broken, absent, audited = 0, [], [], 0
    for wait in read_waits(args.waits):
        if args.objects:
            objects = [o for o in args.objects if o.exists()]
        else:
            source = args.source.resolve()
            objects = sass.objects_for(args.build, source, {source / "src" / wait.source})
        found = 0
        for obj in objects:
            if obj not in listings:
                listings[obj] = sass.disassemble(obj)
            arches = [int(a) for a in re.findall(r"arch = sm_(\d+)", listings[obj])]
            if arches and max(arches) < wait.arch:
                found = -1  # the architecture has none
                continue
            audited += 1
            count, bad = audit(listings[obj], wait, args.list, obj.name)
            found += count
            broken += bad
        kernels += max(found, 0)
        if objects and found == 0:
            absent.append(wait.kernel.pattern)
            print(f"VIOLATION {wait.source}: no kernel '{wait.kernel.pattern}' polls with "
                  f"'{wait.load.pattern}': renamed, or its wait is gone")
    if not listings:
        print("wait audit: no built objects to audit; skipped")
        return 77
    print(f"wait audit: {len(listings)} objects, {kernels} kernels that wait, "
          f"{len(broken) + len(absent)} violations")
    if args.expect is not None:
        missing = [e for e in args.expect if not any(re.search(e, b) for b in broken)]
        extra = [b for b in broken if not any(re.search(e, b) for e in args.expect)]
        print(f"self-test: expected violations missing {missing}, unexpected {extra + absent}")
        return 1 if missing or extra or absent else 0
    if audited == 0:
        print("wait audit: this architecture has none of the kernels; skipped")
        return 77
    return 1 if broken or absent else 0


if __name__ == "__main__":
    sys.exit(main())
