"""Read the pinned trees without checking them out and compare selector inputs."""

import io
import subprocess as sp
import sys
import tarfile
from hashlib import sha256

BASE = "94c3aa15991b0c902f8a3427aa020e2b20ed6175"
HEAD = "c082c157ce4d5b6568c7cea7e754c375d0b212a3"
RULES = "src/ops/generic/relative_fit_inputs.txt"


def projection_digest(snapshot):
    # Same row filter as kernel_facts.cpp projection_sha256.
    keep = []
    dense, chained = True, False
    for line in snapshot.decode().splitlines():
        if line.startswith("columns ") and line.endswith(" wldg_chain"):
            chained = True
        if line.startswith("family "):
            chained = False
            dense = line[7:] in ("mmq", "w4a8", "r8", "vec", "vecmma")
        if dense and line and not line.startswith(("#", "source ")):
            if chained and line.startswith(("rmma ", "columns ")):
                line = line.rsplit(" ", 1)[0]
            keep.append(line + "\n")
    return sha256("".join(keep).encode()).hexdigest()


def inputs(commit):
    raw = sp.check_output(
        [
            "git",
            "archive",
            "--format=tar",
            commit,
            "src",
            "third_party/ggml-quants/src",
        ],
        cwd=sys.argv[1],
    )
    with tarfile.open(fileobj=io.BytesIO(raw)) as tree:
        files = {
            f.name: tree.extractfile(f).read().replace(b"\r\n", b"\n")
            for f in tree
            if f.isfile()
        }
    names = {RULES}
    for rule in files[RULES].decode().splitlines():
        if not rule or rule.startswith("#"):
            continue
        if "*" in rule:
            start, end = rule.split("*")
            hits = {s for s in files if s.startswith(start) and s.endswith(end)}
            if not hits:
                raise ValueError(rule)
            names.update(hits)
        else:
            names.add(rule)
    selected = {
        k: sha256(files[k]).hexdigest()
        for k in sorted(names)
        if not k.startswith(
            ("src/ops/generic/generic_ring", "src/ops/generic/generic_wide")
        )
    }
    digest = sha256(
        "".join(f"{v}  {k}\n" for k, v in selected.items()).encode()
    ).hexdigest()
    print(commit, len(selected), digest)
    for arch in ("75", "86", "89", "120a"):
        facts = projection_digest(
            files[f"src/ops/generic/data/kernel_facts/sm_{arch}.txt"]
        )
        identity = sha256(
            f"projection-kernels/1\n{arch}\n{digest}\n{facts}".encode()
        ).hexdigest()
        print(arch, identity)
    return selected


left, right = inputs(BASE), inputs(HEAD)
changes = [s for s in sorted(set(left) | set(right)) if left.get(s) != right.get(s)]
if changes != ["src/ops/generic/generic_w4a8.cuh"]:
    raise ValueError(changes)
for k in changes:
    print(k, left[k], right[k])
