# IQ3_S paired R8 GateUp

Use Python 3.10+ and run `python3 verify.py --check` from this directory.
`python3 verify.py >cells.csv` rebuilds the summary on Linux. It checks
source manifests, all expected widths and assignment patterns, the raw
ABBA samples and equality logs. No GPU is needed to verify the tables.

## Reproduction

Unpack each source archive into a fresh directory. Build with CUDA 12.8.93
on a Linux host with one visible GPU. Set ARCH=86 for RTX 30, 89 for
RTX 40, or 120a for RTX 50. The samples retain each completed run with its
actual GPU label. No checkpoint, executable or server information is included.

```bash
# odd.tgz
bash run.sh "$ARCH" 7 XPWGS 51361 >run.csv 2>test.log
# coal.tgz
bash run.sh "$ARCH" 7 BLCZHQPF 29127 >run.csv 2>test.log
# both.tgz
bash run.sh "$ARCH" 7 BCDEPQ 68273 >run.csv 2>test.log
# real.tgz
bash run.sh "$ARCH" 11 36197 >run.csv 2>test.log
```

The last command obtains 220 MiB of raw gate and up tensors from
`unsloth/Qwen4-35B-A3B-GGUF`, UD-IQ3_XXS, revision
`e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda`, layer 8. Its manifest verifies
every range and each complete file. It can also use those exact files already
present as gate.bin and up.bin. Activations and assignments are generated.
Real weights use 2048 input features, 512 intermediate rows, 256 experts,
top eight. Other shapes are generated. Correctness checks use gapped
expert IDs and two row layouts. Timings use dense remapped expert IDs,
preserve every slot and row count and rotate through disjoint weight regions.
The three routing regimes draw from 256 experts, a subset of 48, or a
fixed eight. No timing includes activation quantization, routing or Down.

## What was measured

Every arm compares against the matching current kernel A in its source
archive. Each sample alternates A B B A and B A A B. For each shape, the
two timings per arm in a sample are averaged. The summary gives the
median time per arm and median of the paired speed ratios separately.
A multi-width ratio is the geometric mean of these medians. All units
are microseconds per direct GateUp node in a captured graph. These are
kernel experiments, with no claim about throughput of a full model.

- `odd` compares five exact sign decoders. No NT=4 gain reached the target
  on two GPUs. W is a full-warp shuffle control on complete K rounds only.
- `coal` compares activation copies and register limits, including a
  limit by itself (B). Lowering the NT=4 budget spilled on Blackwell.
- `both` splits NT=4 into two pairs. Its repeated-job losses ruled it out.
  For NT=8 the three pairs of arms use minimum CTA counts 6, 7 and 8.
  The second arm in each pair also changes sign decoding. P at NT=8
  keeps the original decode with only a requirement for eight CTAs.
- `real` compares the unchanged A, the seven-CTA D and eight-CTA P.
  No sign or activation change survived. Only complete pairs of K
  rounds on NT=8 are proposed. Partial K rounds are included as
  rejection data. The harness directly invokes the kernel even in
  that rejected regime. The final host guard retains the old path
  there. Synthetic H=2048 F=511 tests incomplete row tiles.
  The actual dispatch is unchanged for short NT, other formats,
  relocated weights, pre-sm80 builds and insufficient shared memory.

## Source and instruction check

The source archives have the licenses of the original project and a
SHA-256 manifest. The local comparison used CUDA 13.4.59 on Windows,
sm120a, C++20, -O3, -DNDEBUG, -lineinfo, -rdc=true and the project
architecture defines. Compare unlinked objects to avoid changes from
constant-pool relocation. With an unlinked production moe_r8_iq3.cu
object and real/main.cu object, run `python sass_check.py prod.obj kit.obj`.
The script compares the cuobjdump instruction text for both instantiated
kernels. The host guard is checked separately. It is not timed in
the direct kernel comparison.
