"""Compare the machine code of two SM86 moe_route CUDA objects."""
import hashlib
import pathlib
import re
import subprocess
import sys

def kernels(obj):
    raw = subprocess.check_output(["cuobjdump", "--dump-sass", obj]).decode("utf-8", "replace")
    chunks = re.split(r"\s*Function :\s*(\S+)[\r\n]", raw)
    seen = {}
    for symbol, body in zip(chunks[1::2], chunks[2::2]):
        # A local namespace contains a source-path checksum.
        symbol = re.sub(r"_[0-9a-f]{8}_", "_X_", symbol)
        words = "".join(re.findall(r"0x[0-9a-f]{16}", body))
        assert symbol not in seen and words
        seen[symbol] = hashlib.sha256(words.encode()).hexdigest()
    return seen

if __name__ == "__main__":
    old = kernels(sys.argv[1])
    new = kernels(sys.argv[2])
    assert old and old.items() <= new.items()
    assert len(new) == len(old) + 1
    assert "select_score_kernel" in next(iter(new.keys() - old.keys()))
    print("unchanged", len(old))
    for symbol, value in sorted(new.items()):
        print("old" if symbol in old else "new", value, symbol)
