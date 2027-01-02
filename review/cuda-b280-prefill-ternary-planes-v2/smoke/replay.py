"""Build the exact smoke harness with headers from the audited master commit."""
from pathlib import Path
from subprocess import check_output, run
import hashlib, sys, tempfile
base = "e438689e3e23c1c53da53faa237d4ace2298d69a"
here = Path(__file__).resolve().parent
repo = Path(sys.argv[1]).resolve()
arch = sys.argv[2]
if not arch.removesuffix("a").isdigit():
    sys.exit("Expected a CUDA architecture, e.g. 86, 89 or 120a")
with tempfile.TemporaryDirectory() as work:
    root = Path(work)
    for line in (here / "files.sha256").read_text().splitlines():
        digest, name = line.split()
        if name in {"main.cu", "kernels.cuh", "run.sh", "src/core/arch_registry_rows.inc"}:
            body = (here / name).read_bytes().replace(b"\r\n", b"\n")
        else:
            body = check_output(["git", "show", base + ":" + name], cwd=repo).replace(b"\r\n", b"\n")
        if hashlib.sha256(body).hexdigest() != digest:
            sys.exit("Source differs: " + name)
        dest = root / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(body)
    run(["bash", "run.sh", arch, "16547", "11"], cwd=root, check=True)
