"""Compare the quantizer sections in the deployment and audit objects with cuobjdump."""

from argparse import ArgumentParser
import csv, hashlib, subprocess as sp, sys, tempfile
from pathlib import Path
from check_words import text_sections


def elf(name):
    with tempfile.TemporaryDirectory() as td:
        sp.run(
            ["cuobjdump", "-xelf", "all", str(Path(name).resolve())],
            cwd=td,
            stdout=sp.DEVNULL,
            check=True,
        )
        (obj,) = Path(td).glob("*.cubin")
        return text_sections(obj)


def compare(output, arch, before, after, trial):
    first, second, kit = map(elf, [before, after, trial])
    shared = sorted(set(first) & set(second))
    for k in shared:
        if first[k] != second[k]:
            raise RuntimeError(("unrelated change", k))
    print(arch, len(shared), "other sections unchanged", file=sys.stderr)
    for label, unit in [("before", first), ("after", second)]:
        keys = [k for k in unit if "ring_quantize_exact_kernel" in k]
        if len(keys) != (1 if label == "before" else 3):
            raise RuntimeError(keys)
        for k in sorted(keys):
            name = (
                k
                if label == "after"
                else k.replace("26ring_quantize_exact_kernel", "18stock_exact_kernel")
            )
            if unit[k] != kit[name]:
                raise RuntimeError((name, "not identical"))
            output.writerow(
                [
                    arch,
                    label,
                    len(unit[k]),
                    hashlib.sha256(unit[k]).hexdigest(),
                    k,
                    name,
                ]
            )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("arch")
    p.add_argument("before", help="unpatched generic_ring.cu object")
    p.add_argument("after", help="patched generic_ring.cu object")
    p.add_argument("trial", help="audit kit main.cu object")
    args = p.parse_args()
    sys.stdout.reconfigure(newline="")
    emit = csv.writer(sys.stdout, lineterminator="\n")
    emit.writerow(
        [
            "arch",
            "side",
            "text_bytes",
            "sha256",
            "deployment_kernel",
            "benchmark_kernel",
        ]
    )
    compare(emit, args.arch, args.before, args.after, args.trial)
