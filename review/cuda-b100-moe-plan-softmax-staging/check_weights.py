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
        "nostep": "606734b19af6a4c3c3e277fb730cd7fa1f25d8bff2b2cf9ba56e524bceef1d67",
        "adapt": "41e3557083b25c5ac9efe19ce8df07cdedc92fe3b25ffccf044b2ecefdeaa54e",
        "mixed": "9e61eb23ac9cb62b5892b3d52f2569e934dd4a1afaffee697728e5031967d6af",
        "proof": "d3196eff2445059605df7edef1a712a85660b3ab7d64d08a34e7672da42f624a",
    }[sys.argv[1]]
):
    raise ValueError("archive content mismatch")
print(
    f"{len(parts)} ranges reconstructed, benchmark tar digest matches", file=sys.stderr
)
