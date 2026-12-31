# Two-scale IQ2 paired R8 GateUp

Run `python3 verify.py --check` with Python 3.10+ from this directory.
Run `python3 verify.py >cells.csv` on Linux to reproduce the summary.
The verifier checks source manifests, expected test widths and cases,
event counts and equality logs without requiring CUDA.

## Reproduction

Unpack each archive in a fresh directory, use CUDA 12.8.93 on Linux
with one visible GPU. Set ARCH=86 for RTX 30, 89 for RTX 40 or 120a
for RTX 50.

```bash
# iq2.tgz
bash run.sh "$ARCH" 7 BKGNP 51814 >run.csv 2>test.log
# iq2c.tgz
bash run.sh "$ARCH" 11 75242 >run.csv 2>test.log
```

The confirmation command obtains 312 MiB of raw expert weights from
`unsloth/Qwen4-35B-A3B-GGUF`, UD-IQ2_XS, revision
`e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda`, layers 0 and 24. Each
directory has a source manifest of chunk and tensor SHA-256 values.
The fetch scripts can also use pre-existing matching gate.bin and up.bin
files in those two directories. No weights or executable files are included.

## Measurements

A is the unmodified R8 kernel at c4a603922. P is the existing paired
entry on the same weights and activations. B is the older AZ control
that fixes only the last butterfly width. The first screen adds K,
constant geometry, G, grid staging by itself, and N, paired reductions
without extra staging. A column named fmt uses 1 for IQ2_XS, 2 for
IQ2_S and 3 for IQ2_S in fragment order. The latter is the converter
default for that type. No mixed-format banks or T>4 cases are timed.

The confirmation checks physical gaps in expert IDs, reversed relocation
tables and synthetic interleaved rows with bias as well as plain rows.
The sm120a check delays job visibility through PDL. Timings use the plain
kernel on disjoint banks with expert IDs remapped densely, generated
quantized activations and top-eight assignments per token. Scatter draws
from all 256 experts, skew from 48 and repeat from a fixed eight. Shapes
other than H2048 F512 have generated weights.

Each sample is two CUDA graph timings per arm, alternating ABBA and BAAB.
The summary stores the median of per-sample mean times for each arm and
the median of paired ratios. Geometric means use equal weight per width.
For the stronger historical control divide the P speed ratio by the larger
of 1 and B's ratio at each width before aggregating. The times are direct
GateUp nodes in microseconds. There is no model speed estimate.

## Instruction check

The local sm120a comparison used CUDA 13.4.59 on Windows,
C++20, -O3, -DNDEBUG, -lineinfo and -rdc=true. Run
`python sass_check.py prod.obj kit.obj` with unlinked
moe_r8_iq2.cu and iq2c/main.cu objects to compare cuobjdump
instruction text for all three formats, 2/4 slots, plain and relocated
addressing, original and proposed entry. The 24 checks in sass.csv
are local evidence. Timing came from the Linux CUDA 12.8.93 runs.
