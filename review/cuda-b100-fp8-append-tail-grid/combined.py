"""Optional cross-check when the standalone FP8 and INT8 changes are combined."""

import csv
from pathlib import Path
import hashlib
import sys
import words

root = Path(__file__).parent
repo = Path(sys.argv[1]).resolve()
is_g64 = (root / "kits/gfinal.tgz").is_file()
for arch in sys.argv[2:]:
    actual = words.compile_unit(repo, arch, "new")
    prior = list(csv.DictReader((root / "windows.csv").open()))
    tested = [
        r for r in prior
        if r["arch"] == arch and r["comparison"] in ("candidate", "bypass")
    ]
    if len(tested) != (32 if is_g64 else 26):
        raise ValueError(arch)
    for r in tested:
        if hashlib.sha256(actual[r["entry"]]).hexdigest() != r["actual_sha256"]:
            raise ValueError((arch, r["entry"]))
    print("sm_" + arch, len(tested), "unchanged entries vs standalone compilation")
