Run python3 verify.py here to validate the archived data and reproduce cells.csv.
Extract replay.tgz and copy kits/ beside its contents for the original file layout. The following
instructions refer to the extracted files.

# Replaying the draft choices reductions

Pinned source 77c8ee1c0. Workloads use generated BF16 rows, signed
zero, NaN and infinity patterns, tails and mixed greedy/noised columns.
Weights and model inference are outside the replay.

## Check the data

Run `python3 -B verify.py` from the directory containing this file with
Python 3.11 or newer. It checks hashes for all files, the timing shapes
and their reversed repetitions, marker lines from the byte checks and
the SM80+ candidate body extracted from the proposed source. It reproduces
`cells.csv` and `results.md`. `python3 -B summary.py` prints sensitivity
counts for alternative workload filters. These are subsets of the data.
They do not require new code paths. The two subsets called DFlash and
MTP correspond to multiple or single steps in this kernel. All measured
heads, batches, temperatures and memory conditions are present.

Each cell takes the geometric mean of the two event times in each
reversed pair, then the median of those pair means for the reported µs.
Ratios and differences are medians of the within-pair ratios and
differences. Before/after µs need not divide or subtract to the displayed
paired numbers. Aggregate ratios weight every cell equally. The sum of
deltas in the sensitivity output is a diagnostic across different
shapes and boards, never an estimate for a server.

## Run on a GPU

Linux with CUDA 12.8.93 for SM86/89 or 13.4.59 for SM120a, Bash and
sha256sum. Pick 86, 89 or 120a for the actual GPU. The flags use whole
program CUDA compilation per src/ops/basic_sources.cmake.

```bash
arch=89
mkdir first holdout
tar -xzf kits/pilot.tgz -C first
tar -xzf kits/confirm.tgz -C holdout
(cd first && bash run.sh "$arch" 8 99251 >run.csv 2>test.log)
(cd holdout && bash run.sh "$arch" 12 99317 >run.csv 2>test.log)
```

A successful run ends with 'ok' in test.log. It checks current and
new kernels as well as two ablations on the same buffers before timing.
The CUDA graphs contain the kernel alone, with 256 threads per block
and one block per 4096-row tile per column. The stream is nonblocking.
Counter and output canaries are reset and checked. A CPU reference checks
ordered choices without sampling noise when there are at most 2,100,000
BF16 elements. On every case, ordered IDs, next token, probabilities,
all tile workspace words and completion tickets agree byte for byte with
the old kernel on repeated replay.

The pilot used both fully warm reuse and a scrub of at least twice L2
and at least 128 MiB. The holdout adds a launch after a separate kernel
regenerates all logits. The fresh write and scrub are outside events.
Warm times average 16 launches below 32 columns and 8 otherwise.
Cold and fresh times measure one call. Event ticks are visible on
short calls, especially on the 50 series. A producer writing logits
on a server may have different cache behavior.

## Exposure

Decision 359 added shared sampling noise for every MTP step and for
DFlash blocks without a selector. See
src/models/qwen3_5/program/speculative/draft_chain.h, step_choices and
block_drafts, src/models/qwen3_5/execution/text.cpp, proposal_argmax,
and src/models/qwen3_5/execution/draft.cpp. DFlash2 has a separate path.
The confirmation uses the documented 90,112-row mapped proposal geometry
(docs/maintainer/decisions.md) and 248,077 public entries in 248,320 BF16
rows (tests/ops/test_draft_choices.cpp). Steps 3, 5, 7 and 11 follow
decision 359. Widths and batches are crossed to assess sensitivity.
No automatic selection of the longest depth for any given model or
batch is implied.

## Source and code generation

In a checkout at 77c8ee1c0 apply candidate.patch and test.patch.
In the holdout directory the old CUDA source is
src/ops/launcher/draft_choices.cu and the new one has the same path under
proposed/. `both.cuh` extracts the latter through the end of the kernel,
in a separate namespace. The pilot has the same algorithm prototyped as
a helper. `warps` changes the first warp reduction, `cross` only the second,
`both` is the proposed change, `stock` the release.

Codegen logs compare whole translation units on Windows with nvcc 12.8
via cuobjdump. No GPU runtime is implied for SM70 or SM75. To regenerate
a Linux comparison, build both objects with the same compiler and use
the matching cuobjdump on PATH. The binary hashes may differ by toolchain.

```bash
D="$PWD"
(cd holdout
flags=(-Iinclude -Isrc -DNINFERNO_BUILD_ARCH=89 -DNINFERNO_WITHOUT_NVFP4 -std=c++20 -DNDEBUG -O3 -rdc=false -arch=sm_89 -c)
nvcc "${flags[@]}" src/ops/launcher/draft_choices.cu -o old.o
nvcc "${flags[@]}" proposed/src/ops/launcher/draft_choices.cu -o new.o
python3 "$D/sass.py" old.o new.o 89)
```

The proposed build should change only draft_choices_kernel on SM80+.
The encoded instructions of draft_chain_continue_kernel are compared
separately. Pre-SM80 builds must keep both functions unchanged.
