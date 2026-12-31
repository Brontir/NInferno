"""Compare emitted code for the two pinned dense W4A8 builds."""

import csv
import hashlib
import struct
import subprocess as sp
import sys
from pathlib import Path


def sections(path):
    data = path.read_bytes()
    if data[:6] != b"\x7fELF\x02\x01":
        raise ValueError(f"{path} is not little-endian ELF64")
    offset = struct.unpack_from("<Q", data, 40)[0]
    stride, count, string_id = struct.unpack_from("<HHH", data, 58)
    if stride != 64:
        raise ValueError(f"{path} has an unexpected ELF section size")
    entries = [
        struct.unpack_from("<IIQQQQIIQQ", data, offset + i * stride)
        for i in range(count)
    ]
    e = entries[string_id]
    names = data[e[4] : e[4] + e[5]]
    out = {}
    for idx, kind, _, _, offset, size, *_ in entries[1:]:
        name = names[idx : names.index(b"\0", idx)].decode()
        if name in out:
            raise ValueError(f"Duplicate section {name}")
        out[name] = (kind, size, data[offset : offset + size] if kind != 8 else b"")
    return out


def sass(path):
    # cuobjdump emits text plus the instruction encodings. Normalize CRLF only.
    h = hashlib.sha256()
    size = 0
    with sp.Popen(
        ["cuobjdump", "--dump-sass", path.name], cwd=path.parent, stdout=sp.PIPE
    ) as proc:
        pending = b""
        for block in iter(lambda: proc.stdout.read(1024 * 1024), b""):
            block = pending + block
            pending = b"\r" if block.endswith(b"\r") else b""
            block = block[: len(block) - len(pending)].replace(b"\r\n", b"\n")
            h.update(block)
            size += len(block)
        h.update(pending)
        size += len(pending)
        if proc.wait():
            raise ValueError("cuobjdump failed")
    return h.hexdigest(), size


def compare(sm, unit, symbols):
    paths = [Path(side) / (unit + sm + ".cubin") for side in ("base", "head")]
    code = [sections(p) for p in paths]
    a, b = code
    changed = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
    print(unit, sm, "different sections", ",".join(changed) or "none", file=sys.stderr)
    bad = set(changed) - {".strtab", ".symtab", ".nv.merc.symtab"}
    if bad:
        raise ValueError(f"Unexpected changes in {unit} on {sm}: {sorted(bad)[:8]}")
    keys = sorted(k for k in a if k.startswith(".text."))
    if not keys:
        raise ValueError(f"No emitted code in {unit}")
    total = 0
    classic = producer = 0
    left, right = hashlib.sha256(), hashlib.sha256()
    for k in keys:
        classic += "11w4a8_kernelI" in k
        producer += "14w4a8_ws_kernelI" in k
        pair = []
        for build, digest in zip(code, (left, right)):
            data = build[k][2]
            digest.update(k.encode() + b"\0" + len(data).to_bytes(8, "little") + data)
            pair.append(hashlib.sha256(data).hexdigest())
        total += len(a[k][2])
        symbols.writerow([sm, unit, k.removeprefix(".text."), len(a[k][2]), *pair])
    if unit == "dense" and (classic, producer) != (14, 4):
        raise ValueError((classic, producer))
    if unit.startswith("generic_w4a8_") and classic < 1:
        raise ValueError(f"No dense W4A8 tiles in {unit}")
    sa, sb = [sass(p) for p in paths]
    if sa != sb:
        raise ValueError(f"Disassembly mismatch in {unit}")
    return [
        sm,
        unit,
        classic,
        producer,
        len(keys) - classic - producer,
        total,
        left.hexdigest(),
        right.hexdigest(),
        sa[1],
        sa[0],
        sb[0],
        " ".join(changed),
    ]


def main():
    summary = csv.writer(sys.stdout, lineterminator="\n")
    summary.writerow(
        "sm unit classic producer other text_bytes base_text_sha256 head_text_sha256 "
        "sass_bytes base_sass_sha256 head_sass_sha256 changed_metadata".split()
    )
    with open("symbols.csv", "w", newline="") as f:
        symbols = csv.writer(f, lineterminator="\n")
        symbols.writerow("sm unit symbol bytes base_sha256 head_sha256".split())
        for sm in ("89", "120a"):
            for unit in (
                "dense",
                "generic_w4a8_codebook",
                "generic_w4a8_ggml32",
                "generic_w4a8_superblock",
                "generic_w4a8",
            ):
                summary.writerow(compare(sm, unit, symbols))
                sys.stdout.flush()


if __name__ == "__main__":
    sys.stdout.reconfigure(newline="")
    main()
