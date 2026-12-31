"""Read the GGUF v3 tensor table from a cached header, without model runtime dependencies."""

import hashlib, io, struct, sys, csv
import urllib.request as ur
from pathlib import Path

simple = {
    0: "B",
    1: "b",
    2: "H",
    3: "h",
    4: "I",
    5: "i",
    6: "f",
    7: "?",
    10: "Q",
    11: "q",
    12: "d",
}


def read_header(raw):
    f = io.BytesIO(raw)

    def take(n):
        if not (0 <= n <= len(raw)):
            raise ValueError("invalid length")
        b = f.read(n)
        if len(b) != n:
            raise ValueError("truncated header")
        return b

    def val(fmt):
        return struct.unpack("<" + fmt, take(struct.calcsize("<" + fmt)))[0]

    def string():
        return take(val("Q"))

    def item(t):
        if t in simple:
            return val(simple[t])
        if t == 8:
            return string()
        if t != 9:
            raise ValueError("unknown GGUF type")
        at, count = val("I"), val("Q")
        if at in simple:
            take(count * struct.calcsize("<" + simple[at]))
        else:
            for _ in range(count):
                item(at)

    if take(4) != b"GGUF" or val("I") != 3:
        raise ValueError("GGUF 3 expected")
    nt, nkv = val("Q"), val("Q")
    metadata = {}
    for _ in range(nkv):
        key = string().decode()
        metadata[key] = item(val("I"))
    alignment = metadata.get("general.alignment", 32)
    if alignment != 32:
        raise ValueError("expected 32-byte alignment")
    table = {}
    for _ in range(nt):
        key = string().decode()
        dims = tuple(val("Q") for _ in range(val("I")))
        typ, offset = val("I"), val("Q")
        if key in table or offset % alignment:
            raise ValueError("invalid tensor table")
        table[key] = (typ, dims, offset)
    base = (f.tell() + alignment - 1) // alignment * alignment
    if base > len(raw):
        raise ValueError("truncated header")
    return base, table, metadata


INPUTS = {
    "UD-IQ2_M": [
        "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda/UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf",
        15092736096,
        11006560,
        "f82df46bf84e1a2c6e94901bd71850f84957b4b1d6ad4bc2915c568252ad14f9",
    ],
    "UD-IQ2_S": [
        "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda/UD-IQ2_S/Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf",
        14020075616,
        11006560,
        "01e250ae121b300b3265ac941777930e3abb973c6986f86eeee981014ca1c06c",
    ],
    "UD-IQ2_XS": [
        "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda/UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf",
        12999819360,
        11006560,
        "785ea5fa54fd1afc0492942972e331af6c0b3a9c48dfc840e6aeb7c86d4b42e5",
    ],
    "UD-IQ2_XXS": [
        "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf",
        12396617824,
        11006560,
        "1808f5a59c1d84fffde2635ef53b1f8ea036209b2bedc9ea7fc25c733ef0a376",
    ],
}


def header(quant):
    url, size, n, expected = INPUTS[quant]
    if len(sys.argv) > 1:
        with (Path(sys.argv[1]) / quant / "header0.bin").open("rb") as f:
            raw = f.read(n)
    else:
        req = ur.Request(
            url + f"?download=true&off=0&n={n}",
            headers={"Range": f"bytes=0-{n - 1}", "Accept-Encoding": "identity"},
        )
        with ur.urlopen(req, timeout=30) as fd:
            if (
                fd.status != 206
                or fd.headers.get("Content-Range") != f"bytes 0-{n - 1}/{size}"
            ):
                raise ValueError("header range mismatch")
            raw = fd.read(n + 1)
    if len(raw) != n or hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("header digest")
    return read_header(raw)


if __name__ == "__main__":
    sys.stdout.reconfigure(newline="")
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(["quant", "role", "tensor", "ggml_type", "k", "rows", "offset"])
    for q in INPUTS:
        b, t, m = header(q)
        for i in range(41):
            for sub in ["attn", "ffn"]:
                for proj in ["down_inject", "up"]:
                    name = f"blk.{i}.hc_{sub}_{proj}.weight"
                    typ, dims, r = t[name]
                    w.writerow(
                        [q, "trunk" if i < 40 else "draft", name, typ, *dims, b + r]
                    )
