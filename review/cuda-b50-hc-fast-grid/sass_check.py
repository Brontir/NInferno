#!/usr/bin/env python3
"""Compare CUDA objects with the recorded SASS for the same compiler and flags."""
from pathlib import Path
import hashlib
import re
import shutil
import subprocess
import sys

if not __debug__ or len(sys.argv) < 3:
    raise SystemExit("usage: python3 sass_check.py NINFERNO_ROOT production.o grid120.o [...]")

src = Path(sys.argv[1]).resolve() / "tools"
sys.path.insert(0, str(src))
import pdl_sass_audit as pdl

rules = pdl.read_allow(src / "pdl_prewait_loads.txt")


def kernels(obj):
    text = pdl.disassemble(obj)
    functions = pdl.parse(text)
    loads = pdl.prewait_loads(functions)
    names = sorted({pdl.unstatic(k) for k in functions})
    tool = shutil.which("cu++filt") or "c++filt"
    decoded = subprocess.check_output(
        [tool], input=("\n".join(names)+"\n").encode()).decode().splitlines()
    assert len(names) == len(decoded)
    mapping = dict(zip(names, [s.replace("::<unnamed>::", "::") for s in decoded]))
    pre = {}
    for key, reads in loads.items():
        name = pdl.kernel_key(key, mapping)
        allow = set().union(*(args for pattern, args in rules if pattern.search(name)))
        offsets = {x[2] for x in reads}
        assert not offsets - allow, (name, offsets - allow)
        pre[key] = ",".join(sorted(offsets)) or "-"
    rows = {}
    for section in text.split("Function : ")[1:]:
        symbol = section.splitlines()[0].strip()
        match = re.search(r"(up_kernel|down_kernel|reduce_kernel).*", symbol)
        if not match:
            continue
        key = match[0]
        assert key not in rows and symbol in pre
        bits = re.findall(r"/\* (0x[0-9a-f]{16}) \*/", section)
        assert bits and len(bits) % 2 == 0
        digest = hashlib.sha256("".join(bits).encode()).hexdigest()
        rows[key] = f"{key} {len(bits)//2} {digest} {pre[symbol]}"
    return sorted(rows.values())


for filename in sys.argv[2:]:
    obj = Path(filename)
    recorded = Path(__file__).parent / "sass" / (obj.stem+".sass.txt")
    expected = recorded.read_text().splitlines()
    actual = kernels(obj)
    assert expected == actual, f"{obj} has {len(set(expected)^set(actual))} differing records"
    print(f"PASS {obj} {len(actual)} kernels, no unauthorized parameters before wait")
