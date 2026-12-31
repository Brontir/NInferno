# Qwen4 QSA over INT8 keys, row attention replay

Use Python 3.9+ from this directory. The supplied candidate checkout
needs the original git object `b62d9c4328ad4e62af640b5302a8acb443ef1aa0`.
The source and statistical checks use the Python standard library.

```sh
python3 source_check.py /path/to/checkout
python3 rank_check.py
python3 verify.py >recomputed.csv
diff -u cells.csv recomputed.csv
python3 analysis.py
mkdir rerun
tar -xzf kits/balance.tgz -C rerun
(cd rerun && bash run.sh 89 9 30293 >run.csv 2>test.log)
python3 check_sass.py /path/to/checkout kits/pilot.tgz 86 89 120a
```

The replay needs a Linux NVIDIA host with nvcc and g++.
Use 86 on RTX 3090, 89 on RTX 4080 Super or 4090, and 120a on
the 50 series. A fresh run can be placed in `results/balance/RTX_name/`
and analyzed via `python3 verify.py results >new.csv` and
`python3 analysis.py results`. Absolute timings will vary. The last
command in the example above is a separate comparison of sibling
kernels using the unmodified production translation unit. It requires
nvcc and cuobjdump and runs without a device.

## What the experiment covers

Timed scope begins with Q, selected pools and an already populated,
paged INT8 KV cache. It ends after the split merge including the output
gate, or the whole-row kernel when a large grid takes that route.
Inputs are synthetic and use nonidentity page maps. Data, queries,
gates and selection masks rotate across up to ten layers per graph.
A memory limit reduces the layer count for large batches or long
histories. `layers` is the actual graph count. Timestamps are divided
by that count. No model download, private data, KV append or index
construction is part of the test.

The pilot runs the kernels directly. All subsequent phases call
`row_attention_cached` with production scratch sizing and the real
merge choices. A is the original kernel and launcher with renamed
symbols. B in the launch, repeat, controls and balance phases is the
actual candidate. The isolated process supplies an arena over a
borrowed device span and a CUDA error shim. It uses the repository's
tensor and dtype implementations.

Pilot uses one path. For later phases, the verifier identifies which
row implementation runs from the physical SM count, context envelope,
width and batch. At these sizes the large-grid branch is `whole`.
For split grids, `long` means at least 65 words, `one` a single word,
and `dense` the 33–64-word route exceeding half a wave. All three are
target cells. `unchanged` denotes the one- or two-word-per-lane paths.
The sample sets include both 16/2 and 24/2 query/KV head layouts.
Only the former is used for the Qwen4 35B ten-layer price.

## Workloads and controls

- `pilot`, seven trials with seed 42781. A shipped code, B native
  query magnitude maximum only, C prune disjoint thread ranges,
  D separate ID list plus early Q and pruning, E publish a leader
  per contributing word plus early Q, F direct page lookup from
  producing lanes, G early Q alone, H E plus B. The additional
  `over_best` pilot metric takes the faster of A and B in each trial.
- `launch`, nine trials with seed 59233. `repeat` uses exactly the
  same archive and seed on separate hardware. Each has 276 timed
  shapes plus 74 additional checks, including loose context envelopes,
  invalid rows, zero selections, short tails and ungated runs.
- `controls`, nine trials with seed 76153. The 36 timings target
  sibling dispatches. On 5060 Ti six actually use the optimized
  33–64 word branch. The verifier separates these rows.
  Four standalone cases exercise every BF16
  query input pattern in long split calls.
- `balance`, nine pairs of mirrored trials with seed 30293. Same
  production source and shapes as launch. Adds an untimed warm call
  per mirror and pairs every randomized trial with the opposite order.
  Sample 2i and 2i+1 in the raw files make one balanced trial.
- Mask 0 selects up to 512 random complete pools. Mask 1 combines a
  run of 384 pools with random choices. Mask 2 takes the earliest
  pools. Mask 5 uses a run of 208, 256 dispersed pools and the latest
  48. Mask 6 shares 384 selected pools between rows in the same layer
  and sequence. Current incomplete pools are appended when present.
  Masks 3, 4 and 7 exercise reverse order, short arbitrary counts
  and the BF16 extremes in correctness cases.

Each run compares the first and last layer in a graph against A
before timing. Checks include untouched bytes, FP32 partials, maxima
and sums, and final BF16 outputs. The production harness compares
the entire scratch span and both input-independent guard regions on
scratch and output. Additional correctness cases use one layer.
`rank_check.py` separately simulates CTA range ownership and all
32 slots against sorted set-bit positions, including 1,024 possible
skip/held pairs.

## Timing details

After two warm graph launches, measure CUDA events on one stream in
shuffled order and then reverse order. Average the two observations
of an arm for a trial. In balance, average the two mirrors before
taking the ratio. Report medians of paired speedups and savings and
geometric means across shapes. Time columns use separate medians,
so they need not divide or subtract to the reported paired result.
The launch and repeat files retain all results, including trials
where the first timed graph paid a delay regardless of the arm.
No measurement is clipped, discarded or selected by the winner.
The price table in `analysis.py` multiplies per-call savings by ten
for ten trunk layers and reports the median and range across masks.
It is an estimate from the isolated kernel measurements.

Pre-existing compiler warnings can appear in the raw logs.
`check_sass.py` reports both matching and different code words for
the six untouched-algorithm siblings per architecture. The included
local comparison used CUDA 13.4.59. Performance logs use CUDA 12.8.
