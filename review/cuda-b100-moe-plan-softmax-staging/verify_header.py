"""Read the GGUF v3 tensor table from a cached header, without model runtime dependencies."""

import hashlib, io, struct, sys, json, tarfile, urllib.request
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


manifest = Path(__file__).parent / "kits/nostep.tgz"
with tarfile.open(manifest) as f:
    m = json.loads(f.extractfile("manifest.json").read())
count = m["header_bytes"]
req = urllib.request.Request(
    m["url"] + "?download=true&off=0&n=" + str(count),
    headers={
        "Range": f"bytes=0-{count - 1}",
        "Accept-Encoding": "identity",
        "User-Agent": "NInferno-cuda-validation/1.0",
    },
)
with urllib.request.urlopen(req, timeout=22) as f:
    if (
        f.status != 206
        or f.headers.get("Content-Range") != f"bytes 0-{count - 1}/{m['shard_bytes']}"
    ):
        raise ValueError("header range")
    raw = f.read(count + 1)
if len(raw) != count or hashlib.sha256(raw).hexdigest() != m["header_sha256"]:
    raise ValueError("header hash")
base, table, metadata = read_header(raw)
if base != count:
    raise ValueError("payload start")
gates = [k for k in table if k.endswith(".ffn_gate_inp.weight")]
if len(gates) != 48:
    raise ValueError("gate count")
for name in gates:
    if table[name][:2] != (0, (2560, 512)):
        raise ValueError(name)
for row in m["ranges"]:
    typ, dims, offset = table[row["name"]]
    if (typ, list(dims), base + offset) != (row["type"], row["dims"], row["offset"]):
        raise ValueError(row)
url = "https://huggingface.co/Qwen/Qwen3.8-Flash-Next/resolve/812d96e10a0dd82b69d749e68693698cf6c36daa/config.json"
with urllib.request.urlopen(url, timeout=22) as f:
    b = f.read(250000)
if (
    hashlib.sha256(b).hexdigest()
    != "889658f2508e8c61d409b02e70e0d78d8d4452ec65aaafbe129805d213d2e74b"
):
    raise ValueError("configuration hash")
cfg = json.loads(b)
c = cfg.get("text_config", cfg)
for k, v in {
    "num_experts_per_tok": 10,
    "num_hidden_layers": 48,
    "num_experts": 512,
    "hidden_size": 2560,
}.items():
    if c[k] != v:
        raise ValueError(k)
print("Confirmed 48 gate matrices and both sample offsets, 512 experts, top 10")
