"""Verify every PR GPU row and all numeric columns against the raw-derived tables."""
import json
import re
import sys
from pathlib import Path

root = Path(__file__).parent
records = json.loads((root / "runs.json").read_text())
full = (root / "results.md").read_text().splitlines()
if len(sys.argv) > 1:
    public = Path(sys.argv[1]).read_text().splitlines()
else:
    public = (root / "tables.md").read_text().splitlines()
expected = []
for stage in ("chat", "mixed", "held", "hold", "rotate", "extra"):
    names = sorted(gpu for s, gpu, *_ in records if s == stage)
    begin = next(i for i, line in enumerate(full) if line.startswith("|" + stage + "|"))
    rows = full[begin + 1 : begin + 1 + len(names)]
    if [row.split("|")[1] for row in rows] != names:
        raise ValueError(stage)
    for row in rows:
        values = row.split("|")[1:12]
        values[0] = values[0].replace("_", " ")
        expected.append("|" + "|".join(values) + "|")
actual = [line for line in public if line.startswith("|RTX ")]
if expected != actual:
    raise ValueError("Board identity or timing mismatch")
if any(re.match(r"^\|\d{1,4}", line) for line in public):
    raise ValueError("Missing card family")
if any(line.count("|") != 12 for line in public if line.startswith("|")):
    raise ValueError("Column count")
print(f"Verified {len(expected)} GPU rows including counts and before/after times.")
