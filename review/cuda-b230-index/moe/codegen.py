"""Verify old kernels have identical instruction words. Accept CUDA objects for a fresh comparison."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys


def kernels(path):
    raw = subprocess.check_output(["cuobjdump", "--dump-sass", path]).decode("utf-8", "replace")
    chunks = re.split(r"\s*Function :\s*(\S+)[\r\n]", raw)
    seen = {}
    for symbol, body in zip(chunks[1::2], chunks[2::2]):
        # Compiler-generated anonymous namespace hashes may differ by source file.
        symbol = re.sub(r"_[0-9a-f]{8}_", "_X_", symbol)
        symbol = re.sub(r"_cu_[0-9a-f]{8}", "_cu_", symbol)
        words = "".join(re.findall(r"0x[0-9a-f]{16}", body))
        assert symbol not in seen and words
        seen[symbol] = hashlib.sha256(words.encode()).hexdigest()
    return seen


def check(unit, old, new):
    assert old and old.items() <= new.items()
    additions = new.keys() - old.keys()
    assert additions
    allowed = ("pad_expert_rows", "consume_direct_kernel", "ballot_prestage_kernel", "diagonal_gate")
    assert all(any(name in sym for name in allowed) for sym in additions)
    print(f"{unit}  {len(old)} identical, {len(additions)} added")


if __name__ == "__main__":
    if len(sys.argv) == 3:
        check("objects", kernels(sys.argv[1]), kernels(sys.argv[2]))
    else:
        assert len(sys.argv) == 1
        data = json.loads(Path(__file__).with_name("instruction-hashes.json").read_text())
        assert len(data) == 6
        for key, pair in data.items():
            check(key, *pair)
