# Replaying the INT8 G64 prompt comparison

Use Python 3.9+ from this directory. The supplied checkout needs the
original git object `c4a603922a16155feefc2b86e6fdd686607c2663`.

```sh
python3 source_check.py /path/to/checkout
python3 verify.py >recomputed.csv
diff -u cells.csv recomputed.csv
python3 analysis.py
mkdir rerun
tar -xzf kits/confirm.tgz -C rerun
(cd rerun && bash run.sh 89 9 87223 >run.csv 2>test.log)
python3 check_sass.py /path/to/checkout kits/confirm.tgz 86 89 120a
```

The last command needs nvcc and cuobjdump but no device. Three existing
declarations in `settle_scales` were realigned after timing. The checker
compiles `prompt_launch.cu` twice and compares the eight production
INT8 kernels at each architecture. `sass-local.log` records CUDA 13.4.59.
The measured CUDA 12.8 source is preserved inside the kit.

## Phases and arms

- Pilot, 7 trials, seed 67453. A stock. B paired x4 key loads. C
  integer bias conversion. D early vote on V scales above eight.
  E packed value scales. F four PV D blocks instead of two. G B+D+E.
  H all changes. The best isolated effect was only about 1%.
- Next, 7 trials, seed 83641. A stock. B native query magnitude maximum.
  C also votes on V. D uses the same magnitude maximum on V. E and F
  widen PV in C and D respectively. The wider pass added little.
- Confirm, 9 trials, seed 87223. A stock. B the pilot's V vote alone.
  C the actual candidate, native unsigned magnitude maxima for Q and V.
  `over_current` uses A. `over_best` also allows the unpublished B
  alternative by taking the faster of A and B in each trial.

The 168 final timings include 64 widths at or below 256 reachable via the
explicit prefill route. The remaining 104 are above the grouped-width
limit and use the prompt kernel also on ordinary fast calls. Each head
pair has eight extra correctness cases with padding or outlying scales.
Separate CUDA tests compare query bytes and FP32 group scales for every
BF16 bit pattern, and V shifts plus the post-shift half scale bits for
all 65,536 half patterns, both repeated and as single outliers. This
covers signed zeros, infinities and NaNs without requiring finite
attention responses to nonfinite inputs.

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
the final run. The two early screens use 16/2 and 24/4.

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
