"""List every changed fallback instruction on SM120a and check opcode counts."""

from pathlib import Path
from collections import Counter
import csv, hashlib, re, sys
import words


def diff(objects, rows):
    kernels = {}
    for role, which in [("old", "actual_sha256"), ("new", "reference_sha256")]:
        obj, asm = objects[role]
        for name, inst in asm.items():
            m = re.search(r"score_mma_kernelILi([124])ELi1ELi([28])EE", name)
            if not m:
                continue
            k = tuple(map(int, m.groups()))
            b = obj[k[0], 1, k[1], False]
            if hashlib.sha256(b).hexdigest() != rows[k][which]:
                raise ValueError(k, role, "hash of fallback kernel differs")
            kernels[k, role] = b, inst
    if len(kernels) != 12:
        raise ValueError("expected six kernel pairs")
    for k in sorted(rows):
        b0, old = kernels[k, "old"]
        b1, new = kernels[k, "new"]

        def ops(x):
            return Counter(l.split()[1 if l.startswith("@") else 0] for l in x.values())

        if len(b0) != len(b1) or ops(old) != ops(new):
            raise ValueError("changed opcode counts", k)
        for i in range(0, len(b0), 16):
            if b0[i : i + 16] != b1[i : i + 16]:
                yield [
                    *k,
                    f"{i:04x}",
                    old[i],
                    new[i],
                    b0[i : i + 16].hex(),
                    b1[i : i + 16].hex(),
                ]


if __name__ == "__main__":
    objects = {}
    for role in ("old", "new"):
        asm = {}
        objects[role] = (
            words.compile_unit(Path(sys.argv[1]).resolve(), "120a", role, asm),
            asm,
        )
    rows = {
        (int(r["heads"]), int(r["tiles"])): r
        for r in csv.DictReader((words.root / "windows.csv").open())
        if r["same_text"] == "0"
    }
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(["heads", "tiles", "offset", "old", "new", "old_hex", "new_hex"])
    w.writerows(diff(objects, rows))
