"""The plan counts the same weights from a GGUF's header as from the file it is converted to (#2316).

    python plan_weights_test.py NINFERNO_CONVERT PLAN_WEIGHTS_PROBE

`--plan --no-load` reads a header, a start the converted file: what the two count apart is memory
the choice deals out twice or not at all. One small model of each family with a builder here, those
with what the converter stores otherwise than the GGUF among them: matrices in F32, rows of Q8_0
that are no multiple of 128 values, and tables a start keeps in host memory. Inkling 2 has no
builder. A Gemma 4 E2B whose file has keys and values that no layer reads is in test_plan_facts.cpp.

Exits 77 (skipped) without numpy, torch or gguf.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
# These exit 77 themselves where a package is missing.
from synthetic_gguf import Q, dense_case, gemma_case, gguf, gpt_oss_case, qwen_case  # noqa: E402
import synthetic_nemochonk  # noqa: E402
import synthetic_nemotron_trunk  # noqa: E402
import synthetic_qwen4  # noqa: E402


def nemotron(work: Path) -> Path:
    work.mkdir(parents=True)
    synthetic_nemotron_trunk.write_trunk(work / "model.gguf", True, vocabulary=True)
    return work / "model.gguf"


def nemochonk(work: Path) -> Path:
    synthetic_nemochonk.write(work / "model.gguf", 2, True)
    return work / "model.gguf"


CASES = {
    "qwen3.5": lambda w: qwen_case(w, False, {"attention": Q.Q6_K, "gdn": Q.Q4_K, "mlp": Q.Q8_0}, 2, q8_ggml=True)[0],
    # Every matrix in blocks: the default recipe would quantize a BF16 one here.
    "qwen3.5 moe": lambda w: qwen_case(w, True, {"experts": Q.Q8_0, "attention": Q.Q6_K, "gdn": Q.Q4_K,
                                                 "mlp": Q.Q8_0, "embedding": Q.Q6_K}, 4, q8_ggml=True)[0],
    "qwen4": lambda w: synthetic_qwen4.build_gguf(synthetic_qwen4.build(w / "checkpoint"), w / "gguf")[0],
    "gemma 4": lambda w: gemma_case(w, False, "iq4", 8)[0],
    "gemma 4 moe": lambda w: gemma_case(w, True, "iq4", 10)[0],
    "gemma 4 e2b": lambda w: gemma_case(w, False, "tables", 19, small=True)[0],
    "gemma 4 e2b bf16": lambda w: gemma_case(w, False, "bf16", 18, small=True)[0],
    "gpt-oss": lambda w: gpt_oss_case(w, 60)[0],
    "qwen3": lambda w: dense_case(w, "qwen3", {"attention": Q.Q4_K, "mlp": Q.Q6_K}, 36)[0],
    "muse glimmer": lambda w: dense_case(w, "muse", {"attention": Q.Q3_K, "mlp": Q.Q4_K}, 58, tied=False)[0],
    "nemotron 3.5": nemotron,
    "mistral 5 nano": nemochonk,
}


def slack(path: Path) -> int:
    """What a plan may count otherwise: vectors (some F32 ones are written in BF16) and the planes
    of a matrix, which begin on 256 bytes."""
    tensors = gguf.GGUFReader(path).tensors
    vectors = sum(int(t.n_bytes) for t in tensors if sum(int(n) > 1 for n in t.shape) < 2)
    return vectors + 512 * len(tensors)


def main() -> int:
    native, probe = (str(Path(a).resolve()) for a in sys.argv[1:3])
    errors = []
    with tempfile.TemporaryDirectory(prefix="ninferno-plan-weights-") as tmp:
        for name, build in CASES.items():
            work = Path(tmp) / name.replace(" ", "-")
            source = Path(build(work))
            path = source if source.is_file() else next(source.glob("*.gguf"))
            out = Path(tmp) / f"{work.name}.ninferno"
            for command in ([native, f"--model={source}", f"--out={out}", "--quiet"], [probe, str(path), str(out)]):
                run = subprocess.run(command, capture_output=True, text=True)
                if run.returncode:
                    errors.append(f"{name}: {Path(command[0]).name} failed\n{run.stderr[-2000:]}")
                    break
            else:
                counts = json.loads(run.stdout)
                header, file = counts["header"], counts["file"]
                allowed = slack(path)
                # The file's trunk apart from what it has beside the GGUF's tensors.
                text = lambda c: c["weights"] - c["host_table"] - c["mtp"] - c["other"]  # noqa: E731
                print(f"{name}: trunk {text(header)} and {text(file)} bytes, table {header['host_table']} and "
                      f"{file['host_table']}, routed {header['routed']} and {file['routed']} (allowed {allowed})")
                for what, h, f in (("trunk", text(header), text(file)),
                                   ("host table", header["host_table"], file["host_table"]),
                                   ("routed experts", header["routed"], file["routed"])):
                    if abs(h - f) > allowed:
                        errors.append(f"{name}: the {what} is {h} bytes by the header and {f} by the file")
    for error in errors:
        print(error, file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
