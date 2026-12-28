#!/usr/bin/env python3
"""The reads and writes of a thread's frame (local memory: LDL, STL) in the hot loops of the
kernel families a list names.

    frame_reads.py check --binary BIN --arch 89 --nvcc 13.4.92 [--cuda-bin DIR] [--data DIR]
    frame_reads.py update --binary BIN --arch 89 --nvcc 13.4.92 [--cuda-bin DIR] [--data DIR]
    frame_reads.py count --sass-dump FILE [...] [--data DIR]

ptxas keeps a value in the frame once a thread's registers are all named, which `cuobjdump
--dump-resource-usage` of an object does not say: only the loop's SASS does. A tile that holds an
SM's shared memory leaves L1 28 KiB of the 128, through which its own bytes pass every iteration:
a value read back from the frame then comes from L2, and the CTA's warps wait for it. RTX 4070 Ti
SUPER, the ring tile of Q4_K with 16-bit activations at 64 columns: nine reads a unit are 15 to
25 % of a call, sixteen 11 to 13 %, and the unit's instruction count does not show (14 % fewer
change nothing). An edit of the loop, of what a lane carries across it or of a codec moves the
allocation of every kernel of the family, so the check reads them all.

The families are data: src/ops/generic/data/frame_reads/families.txt says for each how its kernels
are named, how a list names one, and what an iteration of its hot loop runs through (that file's
head has the format and how the loop is found). A new family is a line there.

`check` passes (0) where no kernel of the families reads or writes its frame in the hot loop but
those the list of the architecture allows, each by name with the most it may have and the reason
(sm_<arch>.txt beside the families); 1 where a kernel has more than its line, a line allows more
than its kernel has by now, names none or says no reason, a kernel's flow does not parse, or the
binary holds kernels of a family but fewer than the family's least; 3 on a tool error. A family
none of whose kernels the binary holds is named in the summary and not held to anything. ptxas
allocates by its version, so a list speaks for one nvcc. Under another the check fails (1) where a
family's kernels have more accesses in the mean than its line in families.txt allows any compiler,
or a kernel's flow does not parse: the code no longer keeps its loops out of the frame, and the
lists are to be made anew and read. Within the mean the counts are printed and the check skips (77)
with `FRAME READS NOT CHECKED: ...` as its last line, which tools/audit/ctest_skips.sh reads as a
check that did not run. `update` rewrites the list from the
binary under this nvcc: a kernel keeps its line's reason, a new one gets `TO EXPLAIN`, which
`check` refuses, so a line is never written without somebody saying why the reads stay. `count`
prints the kernels of saved dumps that have any, as a list's lines.
"""

import argparse
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kernel_facts  # noqa: E402
import sass_counts as sc  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))
DATA = os.path.join(ROOT, "src", "ops", "generic", "data", "frame_reads")
FRAME = ("LDL", "STL")
UNEXPLAINED = "TO EXPLAIN"
FIELD = re.compile(r"\{(\w+)(?::([^{}]*))?\}")
HEAD = """# The kernels of the sm_{arch} build that read or write a thread's frame in their hot loop
# (tools/kernel_facts/frame_reads.py; ninferno_frame_reads_test holds every other kernel of the
# families in families.txt to none):
#   family | kernel | the most reads and writes an iteration | why they stay
# nvcc {nvcc}
"""


class Family:
    """A line of families.txt."""

    def __init__(self, name, least, mean, pattern, line, through):
        self.name, self.least, self.mean, self.line = name, least, mean, line
        self.pattern = re.compile(pattern)
        self.through = []  # (opcode, group or None, value)
        for item in filter(None, (t.strip() for t in through.split(","))):
            m = re.fullmatch(r"(\w+)(?:\s+if\s+(\w+)=(\w+))?", item)
            if not m:
                raise ValueError(f"{name}: not `OPCODE` or `OPCODE if group=value`: {item}")
            self.through.append(m.groups())
        groups = set(self.pattern.groupindex)
        asked = {g for g, _ in FIELD.findall(line)} | {g for _, g, _ in self.through if g}
        if asked - groups:
            raise ValueError(f"{name}: the name's pattern has no group {sorted(asked - groups)}")

    def key(self, match):
        """A kernel's line in a list."""
        def field(m):
            value = match.group(m.group(1))
            if m.group(2) is None:
                return value or ""
            words = m.group(2).split(",")
            return words[int(value)] if value is not None and int(value) < len(words) else "?"
        return FIELD.sub(field, self.line)

    def opcodes(self, match):
        """The opcodes this kernel's iteration runs through besides its MMAs."""
        return [op for op, group, value in self.through
                if group is None or match.group(group) == value]


def read_families(data):
    path = os.path.join(data, "families.txt")
    families = []
    with open(path, encoding="utf-8") as f:
        for number, text in enumerate(f, 1):
            text = text.strip()
            if not text or text.startswith("#"):
                continue
            parts = [p.strip() for p in text.split(" | ")]
            if len(parts) != 6 or not parts[1].isdigit():
                kernel_facts.fail(
                    f"{path}:{number}: not `family | least | mean | name | kernel | through`")
            try:
                families.append(Family(parts[0], int(parts[1]), float(parts[2]), *parts[3:]))
            except (ValueError, re.error) as error:
                kernel_facts.fail(f"{path}:{number}: {error}")
    if not families:
        kernel_facts.fail(f"{path}: no family")
    return families


def family_of(families, name):
    """(family, match) of a mangled name, None for a function of no family."""
    for family in families:
        match = family.pattern.search(name)
        if match:
            return family, match
    return None


def iteration(body, through):
    """(blocks, path) of a kernel's hot loop: its basic blocks as (first, last) instruction and the
    blocks of the shortest iteration through every MMA and every opcode of `through`; None where
    the flow does not parse or no loop holds an MMA."""
    succ = sc.successors(body)
    if succ is None:
        return None
    blocks, edges = sc.basic_blocks(body, succ)
    live = sc.reachable(edges)
    dom, preds = sc.dominators(edges, live)
    loops = sc.natural_loops(edges, dom, preds, live)

    def count(block, opcodes):
        first, last = blocks[block]
        return sum(sc.base_opcode(body[i][2]) in opcodes for i in range(first, last + 1))

    marked = {head: sum(count(b, sc.MMA_OPCODES) for b in inside) for head, inside in loops.items()}
    if not marked or max(marked.values()) == 0:
        return None
    head = min((h for h in loops if marked[h] == max(marked.values())), key=lambda h: len(loops[h]))
    path = sc.longest_iteration(
        edges, dom, head, loops[head],
        lambda b: (count(b, sc.MMA_OPCODES),) + tuple(count(b, {op}) for op in through) +
                  (-(blocks[b][1] - blocks[b][0] + 1),), sc.cold_edges(body, blocks))
    return blocks, path


def frame_accesses(body, through):
    """The frame's reads and writes in the hot loop's iteration, None where it is not found."""
    found = iteration(body, through)
    if not found:
        return None
    blocks, path = found
    return sum(sc.base_opcode(body[i][2]) in FRAME
               for b in path for i in range(blocks[b][0], blocks[b][1] + 1))


def counts_of(lines, families, wanted=None):
    """{(family, key): accesses or None} of the families' kernels in SASS text."""
    out = {}
    select = wanted or (lambda n: family_of(families, n) is not None)
    for name, body in sc.iter_functions(lines, select):
        family, match = family_of(families, name)
        key = (family.name, family.key(match))
        n = frame_accesses(body, family.opcodes(match))
        # A kernel disassembled twice (two images of one binary) counts once, by its worst: a
        # loop not found in either, else the most.
        if key not in out:
            out[key] = n
        elif n is None or out[key] is None:
            out[key] = None
        else:
            out[key] = max(out[key], n)
    return out


def read_list(path):
    """(nvcc, {(family, key): (most, reason)}) of a list; `# nvcc VERSION` names its compiler."""
    nvcc, allowed = None, {}
    with open(path, encoding="utf-8") as f:
        for number, line in enumerate(f, 1):
            line = line.strip()
            m = re.match(r"#\s*nvcc\s+(\S+)", line)
            if m:
                nvcc = m.group(1)
            if not line or line.startswith("#"):
                continue
            parts = [p.strip() for p in line.split("|", 3)]
            if len(parts) != 4 or not parts[2].isdigit() or not parts[3]:
                kernel_facts.fail(f"{path}:{number}: not `family | kernel | most | reason`")
            allowed[(parts[0], parts[1])] = (int(parts[2]), parts[3])
    return nvcc, allowed


def binary_counts(a, families):
    """(image, {(family, key): accesses}, {family: kernels}) of the binary's kernels."""
    usage = kernel_facts.resource_usage(a.binary, a.cuda_bin)
    image = kernel_facts.image_arch({arch: None for arch, _, _ in usage}, a.arch)
    names = sorted({n for arch, n, _ in usage if arch == image and family_of(families, n)})
    held = {family.name: 0 for family in families}
    for n in names:
        held[family_of(families, n)[0].name] += 1
    if not names:
        kernel_facts.fail(f"no kernel of {', '.join(held)} in the {image} image of {a.binary}",
                          code=1)
    wanted = set(names)
    return image, counts_of(kernel_facts.sass_lines(a.binary, a.cuda_bin, image, None, names),
                            families, lambda n: n in wanted), held


def summary(image, families, found, held, listed):
    parts = []
    for family in families:
        n = sum(1 for (name, _), v in found.items() if name == family.name and v)
        parts.append(f"{family.name} {held[family.name]} kernels, {n} with the frame in the loop"
                     if held[family.name] else f"{family.name} not in this binary")
    return f"{image}: {'; '.join(parts)}; {listed} listed"


def update(a):
    families = read_families(a.data)
    path = os.path.join(a.data, f"sm_{a.arch}.txt")
    allowed = read_list(path)[1] if os.path.exists(path) else {}
    image, found, held = binary_counts(a, families)
    unparsed = sorted(" ".join(key) for key, n in found.items() if n is None)
    if unparsed:
        kernel_facts.fail(f"the hot loop is not found: {', '.join(unparsed)}", code=1)
    lines = [f"{key[0]} | {key[1]} | {n} | {allowed.get(key, (0, UNEXPLAINED))[1]}"
             for key, n in sorted(found.items()) if n]
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(HEAD.format(arch=a.arch, nvcc=a.nvcc) + "\n".join(lines) + ("\n" if lines else ""))
    print(summary(image, families, found, held, len(lines)) +
          f" in {os.path.relpath(path, ROOT)}, {sum(UNEXPLAINED in line for line in lines)} to explain")
    return 0


def over_the_mean(families, found):
    """What holds of a family under any compiler: its hot loops are found, and in the mean of its
    kernels they have no more accesses than its line allows."""
    bad = []
    for family in families:
        counts = {key: n for key, n in found.items() if key[0] == family.name}
        bad += [f"{' | '.join(key)}: the hot loop is not found"
                for key in sorted(counts) if counts[key] is None]
        total = sum(n or 0 for n in counts.values())
        if total > family.mean * len(counts):
            bad.append(f"{family.name}: {total} reads and writes of the frame an iteration in "
                       f"{len(counts)} kernels, {total / len(counts):.2f} a kernel for the "
                       f"{family.mean:g} allowed any compiler")
    return bad


def check(a):
    families = read_families(a.data)
    path = os.path.join(a.data, f"sm_{a.arch}.txt")
    if not os.path.exists(path):
        kernel_facts.fail(f"no list of the architecture: {path}")
    nvcc, allowed = read_list(path)
    image, found, held = binary_counts(a, families)
    bad = [f"{family.name}: {held[family.name]} kernels, fewer than its least {family.least}: its "
           "name's pattern in families.txt no longer says them" for family in families
           if 0 < held[family.name] < family.least]
    for key in sorted(found):
        n, most, label = found[key], allowed.get(key, (0, ""))[0], " | ".join(key)
        if n is None:
            bad.append(f"{label}: the hot loop is not found")
        elif n > most:
            bad.append(f"{label}: {n} reads and writes of the frame an iteration" +
                       (f", {most} allowed" if most else ""))
        elif n < most:
            bad.append(f"{label}: {n} an iteration, its line allows {most}: lower the line")
        if n:
            print(f"{label} | {n}")
    bad += [f"{' | '.join(key)}: no such kernel in the binary, drop its line"
            for key in sorted(allowed) if key not in found and held.get(key[0], 1)]
    bad += [f"{' | '.join(key)}: its line says no reason" for key in sorted(allowed)
            if UNEXPLAINED in allowed[key][1]]
    print(summary(image, families, found, held, len(allowed)))
    if nvcc is None or nvcc != a.nvcc:
        bad = over_the_mean(families, found)
        for line in bad:
            print("FAIL: " + line)
        if bad:
            print(f"nvcc {a.nvcc}, which no list is of (sm_{a.arch}: {nvcc}), puts the values of hot "
                  "loops into the frame: find what keeps them out of it no longer")
            return 1
        print(f"FRAME READS NOT CHECKED: build nvcc {a.nvcc}, list nvcc {nvcc} (sm_{a.arch}): "
              "the frame's reads not compared")
        return 77
    for line in bad:
        print("FAIL: " + line)
    if bad:
        print("a read of the frame in a hot loop is paid for at every iteration (this file's "
              "head): find what the edit made the lane keep, or list the kernel with its reason "
              f"in {os.path.relpath(path, ROOT)}")
        return 1
    print("frame reads: no hot loop reads its frame but the listed")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    for command in ("check", "update"):
        c = sub.add_parser(command)
        c.add_argument("--binary", required=True)
        c.add_argument("--arch", required=True)
        c.add_argument("--nvcc", required=True)
        c.add_argument("--cuda-bin")
        c.add_argument("--data", default=DATA)
    n = sub.add_parser("count")
    n.add_argument("--sass-dump", required=True, nargs="+")
    n.add_argument("--data", default=DATA)
    a = ap.parse_args()
    if a.command == "check":
        return check(a)
    if a.command == "update":
        return update(a)
    families = read_families(a.data)
    total, framed = 0, 0
    for dump in a.sass_dump:
        with open(dump, errors="replace") as f:
            for key, n in sorted(counts_of(f, families).items()):
                total += 1
                if n is None:
                    print(f"{key[0]} | {key[1]} | the hot loop is not found")
                elif n:
                    framed += 1
                    print(f"{key[0]} | {key[1]} | {n} | ")
    print(f"# {total} kernels, {framed} with the frame in the hot loop")
    return 0


if __name__ == "__main__":
    sys.exit(main())
