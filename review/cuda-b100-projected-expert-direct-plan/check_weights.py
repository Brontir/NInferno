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
        "safe": "f75aa33ab317b4cd71c1daed50787917f273b41f1cc67f2c58ebbe6d13b6c132",
        "test": "9142a032fee2b63477c54299045d270315e368f47e785444f4c3dcc9e1b14f7e",
        "proof": "40157e3db79d21cafbd7b3ad827d1fafcf3b3dc44461dd03c6665fe50ebe95c3",
    }[sys.argv[1]]
):
    raise ValueError("archive content mismatch")
print(
    f"{len(parts)} ranges reconstructed, benchmark tar digest matches", file=sys.stderr
)
