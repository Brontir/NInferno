#!/usr/bin/env python3
"""Check the direct MMA B mapping and BF16 exactness independently of CUDA."""
import math
import struct


def e2m1(x):
    return (-1 if x & 8 else 1) * (0., .5, 1., 1.5, 2., 3., 4., 6.)[x & 7]


def e4m3(x):
    exponent = (x & 127) >> 3
    mantissa = x & 7
    value = math.ldexp(mantissa, -9) if exponent == 0 else math.ldexp(1 + mantissa / 8, exponent - 7)
    return -value if x & 128 else value


def check_precision():
    count = 0
    for scale_byte in range(256):
        if scale_byte & 127 == 127:
            continue
        for code in range(16):
            product = e2m1(code) * e4m3(scale_byte)
            bits, = struct.unpack('<I', struct.pack('<f', product))
            assert bits & 0xFFFF == 0
            assert struct.unpack('<f', struct.pack('<I', bits))[0] == product
            count += 1
    print(count, "finite code-scale pairs exact in BF16")


def check_codes():
    # mma.m16n8k16 B with col-major weights. The lane quad
    # determines the output feature. Each 32-bit register
    # contributes two adjacent K positions.
    seen = set()
    for warp in range(8):
        for lane in range(32):
            for n in range(2):
                row = warp * 16 + n * 8 + lane // 4
                for k16 in range(4):
                    for register in range(2):
                        byte = 32 * row + k16 * 8 + lane % 4 + 4 * register
                        for half in range(2):
                            k = k16 * 16 + register * 8 + 2 * (lane % 4) + half
                            assert 2 * byte + half == row * 64 + k
                            assert row * 4 + k16 == row * 4 + k // 16
                            seen.add((row, k))
    assert seen == {(r, k) for r in range(128) for k in range(64)}
    print(len(seen), "weight nibbles covered once per tile")


def check_stores(columns):
    writes = []
    for warp in range(8):
        for lane in range(32):
            for m in range(columns // 16):
                for n in range(2):
                    for i in range(4):
                        row = warp * 16 + n * 8 + 2 * (lane % 4) + i % 2
                        col = 16 * m + lane // 4 + 8 * (i // 2)
                        writes.append((row, col))
    assert sorted(writes) == [(r, t) for r in range(128) for t in range(columns)]
    capacity = 3 * (columns * 64 * 2 + 128 * 32 + 128 * 4)
    assert columns * 132 * 4 <= capacity <= 48 * 1024
    print(len(writes), "unique outputs,", capacity, "bytes of storage")


if __name__ == '__main__':
    check_precision()
    check_codes()
    for width in (32, 64):
        check_stores(width)
