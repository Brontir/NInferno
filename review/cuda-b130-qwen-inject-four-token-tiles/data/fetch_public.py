"""Read pinned Qwen3.8-Flash-Next HC injection weights. No model or credentials required."""

from pathlib import Path
import json
import urllib.request as ur
from hashlib import sha256
import time, struct, io


def get(url, size, offset, n):
    end = offset + n - 1
    req = ur.Request(
        url + f"?download=true&off={offset}&n={n}",
        headers={
            "User-Agent": "NInferno-cuda-validation/1.0",
            "Range": f"bytes={offset}-{end}",
            "Accept-Encoding": "identity",
        },
    )
    for trial in range(4):
        try:
            with ur.urlopen(req, timeout=25) as fd:
                if (
                    fd.status != 206
                    or fd.headers.get("Content-Range") != f"bytes {offset}-{end}/{size}"
                ):
                    raise ValueError("range refused")
                if fd.headers.get("Content-Encoding", "identity") != "identity":
                    raise ValueError("encoding")
                raw = fd.read(n + 1)
            if len(raw) != n:
                raise ValueError("length")
            return raw
        except Exception:
            if trial == 3:
                raise RuntimeError("range fetch failed") from None
            time.sleep(2**trial)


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


def require(ok, label):
    if not ok:
        raise ValueError(label)


def main():
    data = Path(__file__).parent
    blob = (data / "manifest.json").read_bytes().replace(b"\r\n", b"\n")
    require(
        sha256(blob).hexdigest()
        == "405968e13181fef9fbf3091583eee13224423feb790c81dcdf68b34c5c36abb3",
        "manifest digest",
    )
    m = json.loads(blob)
    path = data / "header.bin"
    raw = (
        path.read_bytes()
        if path.exists()
        else get(m["url"], m["shard_bytes"], 0, m["header_bytes"])
    )
    require(
        len(raw) == m["header_bytes"] and sha256(raw).hexdigest() == m["header_sha256"],
        "header digest",
    )
    base, table, _ = read_header(raw)
    require(base == len(raw) and len(table) == 1223, "header size")
    names = {
        f"blk.{layer}.hc_{kind}_inject.weight"
        for layer in range(48)
        for kind in ("ffn", "attn")
    }
    require({k for k in table if "_inject." in k} == names, "injection coverage")
    for name in sorted(names):
        require(table[name][:2] == (30, (10240, 4)), name)
        require(
            table[name.replace("_inject.", "_down.")][:2] == (8, (10240, 320)), name
        )
    if not path.exists():
        path.write_bytes(raw)
    for r in m["ranges"]:
        name = r["name"]
        offset, n = r["start"], r["bytes"]
        require(
            name in names
            and table[name][2] + base == offset
            and n == 2 * 4 * 10240
            and offset + n <= m["shard_bytes"],
            name,
        )
        p = data / r["file"]
        raw = (
            p.read_bytes() if p.exists() else get(m["url"], m["shard_bytes"], offset, n)
        )
        require(len(raw) == n and sha256(raw).hexdigest() == r["sha256"], name)
        require(
            all((bits & 0x7F80) != 0x7F80 for (bits,) in struct.iter_unpack("<H", raw)),
            name,
        )
        if not p.exists():
            p.write_bytes(raw)
        print(r["sha256"], r["file"], name)


if __name__ == "__main__":
    main()
