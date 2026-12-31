# Replaying the E4M3 prompt comparison

Use Python 3.9+ from this directory. The supplied checkout needs the
original git object `c4a603922a16155feefc2b86e6fdd686607c2663`.

```sh
python3 source_check.py /path/to/checkout
python3 verify.py >recomputed.csv
diff -u cells.csv recomputed.csv
python3 analysis.py
mkdir rerun
tar -xzf kits/final.tgz -C rerun
(cd rerun && bash run.sh 89 9 90829 >run.csv 2>test.log)
```

## Phases and arms

- Pilot, 7 trials, seed 62761. A stock. B paired x4 key loads.
  C one permute before the existing shift. D native widening.
  E native with a reserved-byte fallback. F packed key scales.
  G B+D+F. H B+C+F.
- Confirm, 9 trials, seed 93817. A stock. B paired x4 key loads.
  C native widening on systems with native conversion. Early experiment
  limited to finite values. Only here the additional `over_best`
  column uses the faster of A and B in each trial. The native
  instruction maps reserved codes 0x7f and 0xff to NaNs. The original
  bit operation gives ±480 on that input. Discard this design.
- Allcodes, 7 trials, seed 33791. A stock. B signed PRMT for both
  columns. C signed PRMT for even columns. D double the sign bit.
  E native with a packed half minimum and sign repair. F, G, H are
  B, C, E with x4 key loads and packed scales. Compare all raw codes
  and raw scales. The minimum erases the conversion gain.
- Perm, 7 trials, seed 58423. A stock. B signed PRMT alone. C also
  uses the native query magnitude maximum. D adds x4 and packed
  scales to C. E uses C's maximum and only the even permute.
- Final, 9 trials, seed 90829. A stock. B query reduction only.
  C the actual candidate, native query magnitude maximum plus signed
  byte permutes on both columns. Both arms are new work. Speedups
  compare against stock. `analysis.py` shows the B ablation separately.

All 152 final timings exceed the grouped-width limit of 80, using the
prompt kernel also on ordinary fast calls. Each head pair has four
extra checks with padding and unrestricted value codes. A CUDA test
compares the two FP16 output pairs for every one of the 16,777,216
combinations of one raw byte and a half scale, in each of the four
byte positions with different adjacent values. This covers signed
zeros, infinities and NaNs, including the original folded scale's
behavior. A second test compares query codes and FP32 scales for
each BF16 bit pattern, both repeated and as a single outlier.

## Timing and validation

The archived test output uses a standalone Linux process on one GPU with
CUDA 12.8. Build with nvcc and g++ for 86 on RTX 3090, 89 on RTX 4090,
or 120a on RTX 5070 Ti or 5080. Repeat inside a freshly extracted
directory per phase. The `run.sh` defaults reproduce the recorded trial
count and seed. Each `.tgz` includes a SHA-256 manifest checked before
compilation. For a fresh rerun, place the two outputs in
`results/<phase>/RTX_name/` then use `python3 verify.py results >new.csv`
and `python3 analysis.py results`. Expect different clocks and timings.

Each timing covers `launch_causal_prompt` using the production schedule,
full workspace and all necessary merge kernels for a single B=1 attention
stage. Synthetic BF16 queries and a populated, shuffled page table are
resident on device. Timed runs cover append-style metadata and the
direct cached-read form. "append" in the table means pointers for valid
columns and table rows are supplied. Appending KV itself, projections
and model execution are outside the measurement. The isolated process
provides a one-allocation borrowed arena and CUDA error/current-device
shims. All four D256 head pairs in `causal_geometry.h` are covered in
the final run. Pilot, allcodes and perm use 16/2 and 24/4.

CUDA graphs repeat a call four times up through 4,096 visible keys, twice
above that. Each graph gets two warm launches and then stream-local event
times in randomized order and the reverse order. Raw times are per call
in microseconds. Average each arm's two readings per trial, take the
median of the paired speedups or paired differences for a cell, and
weight each cell equally in geometric means of speedups and times.
Separate medians of times need not divide or subtract to the reported
paired statistics. `swept=0` means parallel and `swept=width` a pure
sweep. Other rows combine stages. `analysis.py` shows resource changes
from ptxas and sensitivity by schedule, metadata, history and head pair.

Every shape also compares the entire BF16 output byte for byte with A.
The driver checks finite writes for all timed outputs, output sentinels
and both work-area guards. Additional checks exercise ragged final pages
and padded positions. `verify.py` checks required shapes, trial counts,
arms, unchanged split metadata, finite positive timings and completion
messages. The extra rows are experiments. The final candidate is C in
the last phase only. `source_check.py` compares its build headers with
the checkout and the renamed stock codec with the original git object.
Compiler warnings about the old value accumulator in prompt/kernel.cuh
can be seen in the raw logs.

For a static SASS instruction count at 16/2, run
`python3 opcodes.py rerun/qsa` with cuobjdump on PATH.
The local counts in the PR used CUDA 13.4.59, sm_120a. CUDA 12.8
may generate a different count. This diagnostic never runs a GPU job.

For the final and confirm phases the best_us and over_best columns take the faster of A and B in each trial. The other phases use A. In final B is the query-only ablation.
