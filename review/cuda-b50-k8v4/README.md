# K8V4 prompt tile replay

Start with the candidate checkout and git object c4a603922a16155feefc2b86e6fdd686607c2663.
Run from this directory. Python 3.9+ uses only the standard library.
The following commands use an NVIDIA build host with Linux, g++, nvcc 12.8
and a supported GPU for a repeat. The two Python commands work without CUDA.

```sh
python3 source_check.py /path/to/checkout
python3 verify.py >recomputed.csv
diff -u cells.csv recomputed.csv
mkdir replay
tar -xzf kits/live.tgz -C replay
(cd replay && bash run.sh 89 9 74729 >run.csv 2>test.log)
```

Use 86 on RTX 3090, 89 on RTX 4090, and 120a on the 50 series.
The archived drivers accept optional trial count and seed. The defaults
for pilot, next, confirm and live are (7, 72413), (7, 80497), (9, 60089)
and (9, 74729). Each archive is self-contained with an internal SHA-256
manifest. For a fresh rerun, place the two outputs under
`results/live/RTX_name/` then run `python3 verify.py results >new.csv`.
Each provided run is the original output after successful exit. The
parser rejects duplicate samples, missing shapes, mismatched splits,
seed or trial count and incomplete correctness logs. It accepts a
subset of device directories for a new run.

## What was measured

One batch of D256 attention over a populated, shuffled page table.
Inputs are synthetic BF16 queries, E4M3 keys, E2M1 value codes, a
half key scale and sixteen E4M3 value scales per token and KV head.
The generated values are finite and deterministic within one build.
No model download, user prompts or runtime secrets are needed.

Both final kits invoke the candidate schedule helper, actual tiled
launcher and kernel. The baseline uses the original kernel renamed
to stock_kernel for coexistence. Its block shape, grid, shared space,
partition and pointers follow the original launcher. The harness
supplies CUDA error and current-device shims for an isolated process.
It warms each graph twice and measures launches in shuffled order,
then the reverse order, with stream-local CUDA events. A graph reuses
the same input and output buffers, with four nodes up to 4096 visible
keys and two thereafter. Times per node are in microseconds.

The controls are A, original 128×64 dispatched schedule, and B, forcing
the original code to 64×64 at the same split count. B is exploratory.
For each trial, average its forward and reverse time. Use the smaller
of A and B in that trial for the extra conservative comparison. Each
shape uses the median of the paired ratios or differences and reports
separate medians of the times. Averages across shapes are geometric,
with equal weight per shape. The ratio of separate time medians may
differ slightly from the median paired ratio. Arithmetic sums in stderr
are over independent shapes and carry no end-to-end interpretation.

- **pilot** probes scheduling, paired value decoding and bulk page loads.
  C reverses query tiles. D issues heads then splits then descending query
  tiles. E issues heads then descending query tiles then splits. F expands
  16 values per scale. G stages complete pages. H combines D, F and G.
- **next** has C equal to pilot H. D shortens QK live ranges. E shortens
  PV. F uses both, G also reduces QK unrolling, H keeps the scalar key
  scale reads with F.
- **confirm** compares A, B and production C on all four head pairs,
  including the one-wave rule for 64 rows. It times row indexing without
  a valid count and separately checks direct indexing, padded valid counts
  and misaligned key scales. All arms compare every FP32 partial, maximum,
  sum and guard byte with A. For the direct, padded and misaligned checks
  only C is compared to A.
- **live** times and compares both metadata kinds passed by the real
  callers. Mode 1 reads a cached row directly. Mode 2 receives valid
  columns and table rows as the append path does, with all columns
  valid. Widths 96, 128, 193, 257, 512, 1024, 2048 and 4096 have
  histories 0 and 8192. Widths 385 and 1536 have history 2037.
  The source in C stays frozen from confirm. This set underlies
  the before/after table.

The graph contains just the tiled attention stage. KV append, allocation,
merge and the rest of the model are outside the measurement. Multiply
the paired microsecond savings per call by the number of applicable
attention layers only for a projection. The integrated oracle cases
are part of `ninferno_softmax_attention_test --kv-dtype k8v4`.
