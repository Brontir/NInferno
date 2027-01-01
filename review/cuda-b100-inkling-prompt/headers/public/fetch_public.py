"""Read two pinned public relative-position bias banks. No model or credentials required."""

from pathlib import Path
import json
import urllib.request as ur
from hashlib import sha256
import time, struct, math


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


def main():
    root = Path(__file__).parent
    blob = (root / "manifest.json").read_bytes()
    if sha256(blob).hexdigest() != "b48c16593f984330d2699d770dcce7219ec0bab96d82abca07e2ca65806446ce":
        raise ValueError("manifest digest")
    m = json.loads(blob)
    for part in m["ranges"]:
        f = root / part["file"]
        if (
            f.is_file()
            and f.stat().st_size == part["bytes"]
            and sha256(f.read_bytes()).hexdigest() == part["sha256"]
        ):
            continue
        raw = get(m["url"], m["shard_bytes"], part["offset"], part["bytes"])
        if sha256(raw).hexdigest() != part["sha256"]:
            raise ValueError("weight digest")
        if not all(math.isfinite(x[0]) for x in struct.iter_unpack("<f", raw)):
            raise ValueError("nonfinite")
        f.write_bytes(raw)


if __name__ == "__main__":
    main()
