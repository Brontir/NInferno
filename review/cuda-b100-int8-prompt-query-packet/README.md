# Query scales for the parallel D256 INT8 prompt

Base `063365870997784c8288a427198f150f3dac0217`, [cache writer #2582](https://github.com/Brontir/NInferno/pull/2582).
This packet measures a full prompt attention call over a cache filled in
advance, including any sweeps and block merges. It includes no cache
writes. The writer is a dependency because it supplies the common
ordered H256 loader used here. The two measurements do not overlap.

Read [results](results.md) and [all cells](cells.csv). Each combination
of board, head pair, width and history is one cell. The primary metric
is the median over calls that launched any parallel work. Also compare
the sum of each cell's median elapsed time. The latter illustrates why
a large relative gain on small calls can coexist with a modest saving
over a collection of long calls.

## What changes

One CTA in the parallel schedule serves a single block of a KV head's
keys, so the Q conversion repeats for every key block. A warp visits
16 query rows, including zero-filled tails. It loads eight consecutive
BF16 elements per lane and applies the same eight butterfly axes and
normalization. A group of eight lanes finds a maximum with three XORs.
The FP32 query scale and inverse still use division, and codes still use
the stock INT8 conversion. Each lane writes eight bytes in the original
swizzle. An unaligned query takes the scalar load in the shared helper.

The new step is a warp transpose. For rows 0 through 7 each lane
retains a single FP32 scale for row `lane & 7` and group `lane / 8`.
All lanes are initialized on row zero. At row 7, four warp shuffles read
that register at lane `8*g + lane/4`, providing the four scales for the
row this lane consumes in QK. The next eight rows populate the second
scale array. This takes eight shuffles per warp rather than the direct
experimental implementation's 64. No scale scratch, barrier, cut, merge
order, token mapping, softmax or session format changes. A sweep packs
queries once over all key blocks, and keeps its original kernel.

## Evidence stages

- `pilot`, four GPUs. B packed V scales, C also packed K scales, D also
  replaced the scale shift loop by the exponent delta. All were rejected.
  The V-scale-only experiment also reproduces an older negative control.
- `query`, two GPUs. B broadcasts the four scales on every query. C uses
  a masked integer maximum. D keeps one scale per lane and transposes
  after eight queries. All three ran on both sweeps and parallel calls.
  D lost up to 3.11% on long contexts, motivating the sweep exclusion.
- **`proof`**, all four registered head pairs. A is the shipped codec.
  B broadcasts immediately in both schedules. C is the proposed
  parallel-only code. A is the only production INT8 prompt implementation
  on this schedule. The last column also compares the fastest other arm,
  including the experimental one. `swept == width` is a complete bypass,
  `swept == 0` is a parallel-only schedule, and the rest have both.

Call availability comes from `causal_prompt_takes` and
`kInt8KvGroupedMaxWidth`. For batch one and SM80+, the prefill profile
can take all the tested widths. Other speed calls require width above
256. The invariant profile bypasses the route. Example geometries in the
tree are Qwen4-35B-A3B's D256 16/2 and Qwen3.8-27B's D256 24/4. The
tests use generated Q and valid cache codes in [-127,127] with represented
half scales and shuffled page mappings. They are operator measurements
at model shapes. There are no model weights or serving throughput claims.

## Confirmation protocol

- Widths 4, 17, 64, 127, 256, 257, 384, 512, 1024, 2048 and 4096,
  with zero and 8192 preceding keys. Mode 0 passes explicit valid and
  table-row arrays, mode 1 uses the default row with occasional signed
  zero and subnormal scales. Each arm uses the full workspace request
  and the current planner. The logs report the selected sweep and block
  counts. Every timed call is compared byte for byte to A first.
- Additional untimed calls exercise ragged valid counts, displaced
  BF16 inputs and loud V scales near and beyond rescaling boundaries.
  Each comparison includes inactive columns, signed zeros and output
  guards. Check both sides of scratch for corruption. The standalone
  raw query check sweeps all 65536 BF16 bit patterns, including infinity
  and NaN, across sixteen distinct rows. It compares all 4096 shared
  codes and all eight FP32 scale registers on every lane. The second
  sweep inserts outliers, displaces the query by one through seven BF16
  elements and makes the last one through four rows invalid. The inherited
  half-scale stress check also covers every FP16 pattern.
- CUDA events around warmed CUDA graphs on reused inputs. Two launches
  of the complete operation for more than 4096 keys, four otherwise,
  averaged per call. Seven shuffled cycles with their reverse order.
  Take the pair average, then the median of A/C minus one in percent.
  Times are separate medians. Sum gain uses sums of those times.
  The harness stores both timings for every arm and cycle. It does
  not record the absolute shuffled order. There is no outlier trimming.

## Replay

From this directory with Python 3.10+ and a checkout with the patch
and its base, use the following commands.

```sh
sha256sum -c SHA256SUMS
python3 verify_source.py /path/to/branch
python3 verify.py > replay.csv
cmp cells.csv replay.csv
python3 summary.py > replay.md
cmp results.md replay.md
bash reproduce.sh proof 89 > fresh.csv 2> fresh.log
bash reproduce.sh proof 120a pinned > fresh120.csv 2> fresh120.log
```

Substitute `pilot` or `query` for earlier stages. The prediction notes
and sources are inside each tar. `runs.json` records compiler, seed and
cycle count. CUDA 12.8.93 with relocatable device code on 86/89, CUDA
13.4.59 with whole-program compilation on 120a. `pinned` downloads and
verifies the NVIDIA compiler wheels in `cuda134/pins.json` into the
temporary run directory. Omit it to use an installed toolkit. A fresh
run's timing is expected to vary.

For the additional offline audit, run `python -B words.py /path/to/branch 86 89`
with CUDA 12.8.93 or use `120a` with CUDA 13.4.59. `windows.csv` records
actual and reference ELF .text hashes before linking for the old and
new production translation units against the benchmark arms. It also
checks all original sweep entries directly. The Windows host compiler
needs the equivalent conditional for a one-element vector constructor
in the harness instead of a ternary involving `std::max`. See the
documented host-only substitution in `words.py`. The GPU measurements
used the original Linux source.
