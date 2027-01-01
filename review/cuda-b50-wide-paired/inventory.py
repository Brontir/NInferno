"""Read the GGUF v3 tensor table from a cached header, without model runtime dependencies."""

import hashlib, io, struct, sys, json, tarfile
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


root = Path(__file__).parent


def check(ok, *info):
    if not ok:
        raise ValueError(info)


def read(item, size):
    buf = []
    for i in range(0, size, 8388608):
        n = min(size - i, 8388608)
        url = item["url"] + f"?download=true&off={i}&n={n}"
        check(url.startswith("https://huggingface.co/"), "host")
        req = ur.Request(
            url,
            headers={
                "Accept-Encoding": "identity",
                "Range": f"bytes={i}-{i + n - 1}",
                "User-Agent": "NInferno-cuda-validation/1.0",
            },
        )
        with ur.urlopen(req, timeout=60) as fd:
            check(
                fd.status == 206
                and fd.headers.get("Content-Range")
                == f"bytes {i}-{i + n - 1}/{item['shard_bytes']}",
                "response",
            )
            check(
                fd.headers.get("Content-Encoding", "identity") == "identity", "encoding"
            )
            p = fd.read(n + 1)
            check(len(p) == n, "inexact size")
            buf.append(p)
    raw = b"".join(buf)
    check(hashlib.sha256(raw).hexdigest() == item["header_sha256"], "header hash")
    base, t, m = read_header(raw)
    check(base == size, "header size")
    (blocks,) = [v for k, v in m.items() if k.endswith(".block_count")]
    return t, blocks - max(
        [0] + [v for k, v in m.items() if k.endswith(".nextn_predict_layers")]
    )


def main():
    if sys.argv[1:] != ["--download"]:
        raise SystemExit("Pass --download to verify six pinned public GGUF headers.")
    expected = json.loads((root / "shapes.json").read_text())
    with tarfile.open(root / "kits/fleetproj.tgz") as a:
        data = a.extractfile("manifest.json").read()
    check(
        hashlib.sha256(data).hexdigest()
        == "1b380c454c88f309252005eabd1a9296db726c815225cbd884946b2c88a0ddfc",
        "manifest",
    )
    headers = {}
    for item in json.loads(data):
        key = item["file"][:-4]
        want = expected[key]
        sha = item["header_sha256"]
        if sha not in headers:
            headers[sha] = read(item, want["header"])
        t, n = headers[sha]
        check(n == want["blocks"], key, "block count")

        def live(i):
            for part in item["parts"]:
                name = f"blk.{i}." + part["key"].split(".", 2)[2]
                if name not in t:
                    return False
                typ, shape, off = t[name]
                if typ != part["type"] or list(shape) != part["dims"]:
                    return False
            return True

        layers = [i for i in range(n) if live(i)]
        check(layers == want["layers"], key, layers)
        print(key, len(layers), layers)


if __name__ == "__main__":
    main()
