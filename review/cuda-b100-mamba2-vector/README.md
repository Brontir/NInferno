Run python3 verify.py here to validate the archived data and reproduce cells.csv.
Extract replay.tgz and copy kits/ beside its contents for the original file layout. The following
instructions refer to the extracted files.

# N128 Mamba2 scan, shared B/C layouts

This packet compares the token-ordered recurrence in
`src/ops/mamba2/mamba2.cu` on commit 67c01e1615794364271e4882c80ebf664e36d1f8.
It tests one existing mathematical route and its data layouts. It
does not change the default tensor-core prefill scan in chunked.cu.

## Reach

Nemotron 3.5 Lightning 30B uses 64 heads, 8 groups, 64 channels per
head and 128 recurrent entries. Each of the 23 Mamba layers calls
`mamba2_scan` in src/models/nemotron_h/pass.cu. The convolution
produces BF16 [6144,T]. The dt slice is [64,T], offset 10240 and
stride 10304 in the BF16 projection. The model stores FP32 state.
The recurrence evolves in FP32 for every state type the operator
accepts. All measurements use generated data with the indicated
shapes, strides, offsets and slot indirection.

`ProgramFamily` in src/models/nemotron_h/program_family.cpp creates
a ScopedInvariantRoutes scope in the exact profile. That profile
does not admit the BF16 chunked scan even for a 4,096-token call.
N128 gives 16 entries per thread and eight lanes per output. A CTA
takes as many channels as divide P within 256 threads. At P64 this
gives 32 channels per CTA, so the grid is (64,2,batch).

SingleTile handles T8, FullTiles the other multiples of eight, and
General handles a partial last tile. The standalone step has its
own entry and replay skips C. A default, unrecorded fast prompt of
at least 32 tokens on native BF16 at P64 N128 uses the tensor-core
route instead. One must not project long-prompt results here onto
that path. On a shorter prompt and for speculative verification
the token-order kernel can run in either profile.

## Layouts

- `stock` is the current operation with its separate B and C planes.
- `v2` and `v4` permute each 2 × 8 or 4 × 8 stripe of that input.
  The consumer loads two or four of its consecutive coefficients
  at once. The swizzle is a permutation of the 32 bank words. In
  the four-wide form, original index 8 e + q maps to
  32 floor(e/4) + 4 q + e%4. Each lane does the same FMAs in
  the same order, then executes its existing eight-lane butterfly.
- `pair` interleaves adjacent FP32 B and C without compression.
  `packed` preserves their original BF16 representation until the
  point of use. No BF16 arithmetic is introduced. `padded` keeps
  the old shared allocation to isolate this layout from occupancy.
- `aligned` declares only the shared-memory alignment.
- `ship` denotes the actual candidate in that particular paired
  production test. See the table in results.md for the phase.

## Reproduction

Unpack the review archive and verify the checksums, raw ordering,
shape sets, rounds, seeds and generated tables with Python 3.10+.

```bash
sha256sum --quiet -c SHA256SUMS
python3 verify.py
```

The following commands target Linux NVCC. Set arch to 86, 89 or
120a. Both Mamba2 translation units belong to ninferno_ops in
src/ops/mamba2/sources.cmake. CMake enables relocatable device code
on this target for generic builds and disables it in the full
Blackwell build. The scripts match these choices. Extract kits
separately. Each checksums its sources.

```bash
arch=86
for phase in pilot tails expanded vector exptest vectest
do
  mkdir "$phase"
  tar -xzf "kits/$phase.tgz" -C "$phase"
done
(cd pilot    && bash run.sh "$arch" 8 102433 >run.csv 2>test.log)
(cd tails    && bash run.sh "$arch" 8 102581 >run.csv 2>test.log)
(cd expanded && bash run.sh "$arch" 10 102703 >run.csv 2>test.log)
(cd vector   && bash run.sh "$arch" 10 102703 >run.csv 2>test.log)
(cd exptest  && bash run.sh "$arch" >run.csv 2>test.log)
(cd vectest  && bash run.sh "$arch" >run.csv 2>test.log)
```

Pilot and tails are extracted-kernel probes. Pilot uses FullTiles
at T16 and larger multiples of eight. Tails includes SingleTile and
General with their original launch shapes. Each puts multiple
alternative layouts in the same randomly ordered, reversed-pair
measurement. The generated kernel header is reproducible with
`python3 transform.py` in the extracted probe.

Expanded and vector compile complete old and proposed mamba2.cu
files and the real chunked.cu and prefill profile. To link both
versions the original TU changes only the names of its public host
entry points. The active launches call ops::mamba2_scan. The harness
requires prefill and invariant scopes, rejection by the chunked
scan, the expected graph-node count, grid, CTA size and dynamic
shared-memory allocation. The expanded form stores one BF16 B/C
pair per word. The vector form issues four-wide aligned reads of
the original FP32 planes. Both cover T8, longer multiples of eight
and incomplete N128 rows. The test only changes the recurrent scan.
For setup, support.cpp supplies DeviceClass fields from the actual
CUDA device properties. The test kits compile the in-tree Mamba2
test, including its independent FP64 reference and single-step
comparison under the invariant prompt profile.

Earlier production probes failed a no-store check on the unmodified
kernel before reaching the candidate. A pageable host copy in the
default stream was not explicitly ordered before resetting state on
the nonblocking test stream. The synchronized replay waits after
uploads and checks the initial state against its source before
the untimed candidate and reference launches. This issue is in
the harness. Earlier failures and their scope are recorded separately.

## Estimator and limits

A single cold graph runs after a scrub of at least twice L2 or
128 MiB. A warm graph runs 2, 4 or 8 calls after priming. Every arm
starts each timed graph with the same state. Reset operations and
the scrub are outside events. A fresh random order is reversed for
the next sample. Within each pair, the time is the geometric mean.
Per-case reported times, ratios and saved times are separate medians
of those paired observations. Per-group ratios are equal-weight
geometric means across cells. See cells.csv for all shapes, including
two sequences and other head counts, and samples for individual times.

The Windows codegen comparisons use separately compiled complete
mamba2.cu translation units. With the matching cuobjdump on PATH use
`python3 sass.py old.obj new.obj 86` and replace 86 as appropriate.
Rows include the count of encoded instructions, loads and stores
by width, FFMA count, and SHA-256 of the hexadecimal words. Any
unchanged-kernel digest includes the kernels identified as unchanged
by the same script. A static instruction count cannot establish
a speedup, and no whole-model throughput was timed here.
