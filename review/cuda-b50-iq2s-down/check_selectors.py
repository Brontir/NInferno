#!/usr/bin/env python3
"""Exhaust every IQ2_S magnitude row, half and four-bit sign mask on CPU."""
from pathlib import Path
import re
import struct
import tarfile


def permute(lo, hi, selector):
    data = lo.to_bytes(4, 'little') + hi.to_bytes(4, 'little')
    return bytes(data[(selector >> (4*i)) & 7] for i in range(4))


def check():
    with tarfile.open(Path(__file__).parent/'kits/proof.tgz', 'r:gz') as archive:
        text = archive.extractfile('tables.inc').read().decode()
        levels = archive.extractfile('src/ops/moe/moe_iq2_levels.cuh').read().decode()
    rows = [int(x, 16) for x in re.findall(r'0x[0-9a-fA-F]{16}', text)]
    levels = levels.split('kIq2sLevels[1024] = {')[1].split('};')[0]
    selectors = [int(x, 16) for x in re.findall(r'0x[0-9a-fA-F]{8}', levels)]
    if not len(rows) == len(selectors) == 1024:
        raise ValueError('incomplete table')
    n = 0
    for index, (row, levels) in enumerate(zip(rows, selectors)):
        for side in (0, 1):
            values = row.to_bytes(8, 'little')[4*side:4*side+4]
            base = int.from_bytes(permute(0x00524140, 0, levels >> (16*side)), 'little')
            for nibble in range(16):
                sign = ((nibble * 0x00204081) & 0x01010101) << 5
                sel = base | sign
                got = b''.join(permute(0x002cc800, 0xc2c14241, sel >> shift)
                               for shift in (0, 16))
                expected = b''.join(struct.pack('<f', -x if nibble & (1 << i) else x)[2:]
                                    for i, x in enumerate(values))
                if got != expected:
                    raise ValueError((index, side, nibble))
                n += 1
    print(n, 'half-row/sign combinations, identical BF16 bytes')


if __name__ == '__main__':
    check()
