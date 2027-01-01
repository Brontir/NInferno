"""Compare a fresh reconstruction against the exact data-bearing benchmark archive."""

import hashlib
import io
import json
import tarfile
import sys
from pathlib import Path

src = Path(__file__).parent / "kits" / (sys.argv[1] + ".tgz")
root = Path(sys.argv[2])
with tarfile.open(src) as archive:
    files = {
        member.name: archive.extractfile(member).read()
        for member in archive
        if member.isfile()
    }
parts = json.loads(files["manifest.json"])["ranges"]
for record in parts:
    name = record["file"]
    data = (root / name).read_bytes()
    if (
        len(data) != record["bytes"]
        or hashlib.sha256(data).hexdigest() != record["sha256"]
    ):
        raise ValueError(name)
    files[name] = data
stream = io.BytesIO()
with tarfile.open(fileobj=stream, mode="w") as archive:
    for name, data in sorted(files.items()):
        member = tarfile.TarInfo(name)
        member.size = len(data)
        archive.addfile(member, io.BytesIO(data))
if (
    hashlib.sha256(stream.getvalue()).hexdigest()
    != {
        "test": "1544ae535d077a74cb5c6e15adb3e3d0b7ad50a63a591c852863c292a759d2e8",
        "proof": "30863a9a99d83c83e3a293d0028077451602d1b700d170929a0209c4c1cd25c6",
    }[sys.argv[1]]
):
    raise ValueError("archive content mismatch")
print(
    f"{len(parts)} ranges reconstructed, benchmark tar digest matches", file=sys.stderr
)
