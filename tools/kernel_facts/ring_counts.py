#!/usr/bin/env python3
"""The instructions a warp of the ring tile runs on its half of a unit, counted in the compiled
kernels, beside the law that prices them (src/ops/generic/generic_ring_shape.h
ring_warp_instructions, with the GROUP and DECODE columns of generic_ring_compiled.h's
NINFERNO_RING_CODECS). For fitting DECODE when a codec's code changes. No GPU.

    cuobjdump -sass -arch sm_86 generic_ring_q4k.cu.o > q4k.sass
    ring_counts.py q4k.sass [...]

A unit is the kernel's loop with the most MMAs, on the shortest path through all of them: a unit
that closes no superblock tile. `closing` is what the longest path adds.
"""

import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sass_counts as sc  # noqa: E402

KERNEL = re.compile(r"ring_kernelINS3_\d*(\w+?)(?:ILi(\d+)EE)?ELi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)"
                    r"ELb(\d)ENS3_8(?:Call|Line)ArgsILb0")


def unit_instructions(body, direct):
    """(the shortest, the longest) unit of a kernel, or None where its flow does not parse."""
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
    cold = sc.cold_edges(body, blocks)
    sizes = []
    for sign in (-1, 1):
        # Through every MMA, every copy to shared memory, and the tile's own quantization.
        path = sc.longest_iteration(
            edges, dom, head, loops[head],
            lambda b: (count(b, sc.MMA_OPCODES), count(b, {"LDGSTS"}),
                       count(b, {"FMNMX"}) if direct else 0,
                       sign * (blocks[b][1] - blocks[b][0] + 1)), cold)
        sizes.append(sum(blocks[b][1] - blocks[b][0] + 1 for b in path))
    return tuple(sizes)


def main(files):
    for name in files:
        with open(name) as text:
            for kernel, body in sc.iter_functions(text):
                m = KERNEL.search(kernel)
                sizes = m and unit_instructions(body, m.group(7) == "1")
                if not sizes:
                    continue
                codec, bits, columns, rows, superblocks, planes, direct = m.groups()
                print(f"{codec + (bits or ''):7s} {rows:>3s} rows x{superblocks} {columns:>2s} columns "
                      f"{8 * int(planes):2d} bits {'own' if direct == '1' else 'launch'} "
                      f"quantizer: {sizes[0]} instructions, closing +{sizes[1] - sizes[0]}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
