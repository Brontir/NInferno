#!/usr/bin/env python3
"""Regenerate cuobjdump tables and compare them to the local CUDA 13.4.59 build."""
from pathlib import Path
import hashlib
import re
import subprocess
import sys


def report(path):
    txt=subprocess.check_output(["cuobjdump","-sass",str(path)]).decode()
    table={}
    for section in txt.split("Function : ")[1:]:
        sym=section.splitlines()[0].strip()
        match=re.search(r"(up_kernel|down_kernel|down_original|reduce_kernel).*",sym)
        if not match:
            continue
        key=match[0]
        if key.startswith("down_kernel"):
            key=key.replace("ELb0EEE","EEE")
        bits=re.findall(r"/\* (0x[0-9a-f]{16}) \*/",section)
        assert bits and len(bits)%2==0
        digest=hashlib.sha256("".join(bits).encode()).hexdigest()
        assert key not in table
        table[key]=(len(bits)//2,digest,section.count("LDL."),section.count("CALL"))
    return "".join(f"{key} {n} {sha} {loads} {calls}\n" for key,(n,sha,loads,calls) in sorted(table.items()))


if __name__ == "__main__":
    if not __debug__ or len(sys.argv)<2:
        raise SystemExit("usage: python3 sass_check.py original86.o subfinal86.o release86.o [...]")
    for filename in sys.argv[1:]:
        obj=Path(filename)
        expected=(Path(__file__).parent/"sass"/(obj.stem+".table")).read_text()
        assert expected==report(obj), obj.name
        print("PASS",obj)
