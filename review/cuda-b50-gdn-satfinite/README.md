Run python3 verify.py here to validate the archived data and reproduce cells.csv.
Extract replay.tgz and copy kits/ beside its contents for the original file layout. The following
instructions refer to the extracted files.

# Exact FP16 chunk-boundary round trip

Source baseline d95532225, src/ops/linear_attention/gated_delta_net/chunked.
These are kernel replays using generated BF16 Q, K, V, gates and FP16
state. Only the recurrence runs inside the timer. The public calls use
the same prepare kernel and packet layouts. No serving claim.

## Selection

- pilot measures the original six FP16 tile variants and the inline
  packed conversion in the same tiles. Its test-only pair helper casts
  a 32-bit word to half2. The release helper instead extracts the two
  half words explicitly with __ushort_as_half.
- compact tests a second, larger design which carries the FP16 pairs
  in registers and in the snapshot. Its private transpose exchanges
  pairs and uses PRMT. Shared tiles read through transposed LDMATRIX.
  It is an experiment, outside the proposed change.
- confirm tests the actual production change and the complete old
  set. No tuning of the released selector. Each kit carries its own
  forecast and frozen sweep in race.cu. In confirm, paired.cuh is
  the new recurrence extracted before host launch wrappers, with
  namespace pair to allow both versions in one translation unit.
  stock.cuh contains the earlier kernel and its value_tile routine.
  Original and proposed full source files are included for audit.
- repeat is the same confirm.tgz with a new seed and twice as many
  measurement pairs. It was added after the two largest cold losses
  appeared in transfer cases. Keep this sensitivity run separate from
  the frozen six-board confirmation. CUDA uses -O3 with -rdc=false for these translation units.

Every sweep checks the old clamp, round-to-nearest-even FP16 conversion
and FP32 widening against the pair helper over all 2^32 single-precision
bit patterns in each lane. Each thread tests 4096 values spaced by
2^20 and the other lane takes their bitwise complements. Each check
compares both resulting FP32 words, including signed zeros and NaNs.
No exhaustive claim over all 2^64 combinations. The primitive converts
the two FP32 inputs independently. The six old tiles at every geometry
are compared to the released current tile and each new tile to the
corresponding old one using all BF16 outputs and state bytes, with
allocation guards.

confirm additionally checks all 65536 FP16 bit patterns as starting
state, an in-place call, and a two-chunk independent oracle both with
one head and with 16 query/key and 32 value heads. A raw key updates
column zero with +/-131072, which must clip to +/-65504. On the first
token of the next chunk the readout rounds that state to +/-65536 in
BF16. This distinguishes the intermediate rounding from final stores.

## GPU replay

Run the following on Linux with nvcc and one GPU. Set sm to 86, 89 or
120a according to hardware. Use the CUDA version beside each sample,
12.8.93 or 13.4.59 on the recorded runs.

```sh
sm=86
for phase in pilot compact confirm
do
  mkdir "$phase"
  tar -xzf "kits/$phase.tgz" -C "$phase"
done
(cd pilot && bash run.sh "$sm" 6 98873 >run.csv 2>test.log)
(cd compact && bash run.sh "$sm" 6 98893 >run.csv 2>test.log)
(cd confirm && bash run.sh "$sm" 8 98947 >run.csv 2>test.log)
mkdir repeat
tar -xzf kits/confirm.tgz -C repeat
(cd repeat && bash run.sh "$sm" 16 99123 >run.csv 2>test.log)
```

No downloads. The scalar test runs before any timings. A disagreement
in the paired helper or a changed state or output terminates the run.
For each width and head count, the caller prepares a fresh packet once
and passes it and the same fixed input state to every arm. In-place
checks run separately. Filtered cases are never included in the old
minimum when they fail to match the deployed old result.

## Interpreting cells.csv

Run `python3 verify.py` from the directory containing this file to
recheck the hashes, paired order, all expected launches, device
selector, scalar test completion, and regenerate both tables in memory.
Requires Python 3.10+ without optimization. `--write` updates tables
when analyzing a local replay with the same samples tree structure.

- q and h count query/key and value heads. t is prompt length.
  32 and 48 value heads paired with 16 query/key heads match Qwen4
  35B-A3B, Qwen3.6 35B-A3B and Qwen3.8 27B kernel geometries. The
  six 8-Q/K transfer geometries only appear in confirmation.
- 8s,16s,32s,64s denote shared-snapshot widths, 32p and 64p carry
  the intermediate state privately. dispatch is the existing tile,
  combining value_tile with the production private-path rules. The
  proposal never changes it. equivalent counts byte-compatible old
  layouts. Each eligible flag, per-layout before/after time and
  speedup is in the same row.
- Cold times one graph launch with CUDA events after a separate cache
  scrub of at least twice L2 and at least 128 MiB. This describes the
  setup, with no assumption that all lines missed. Warm immediately
  primes the same graph with one launch. The pilot and compact time
  one more launch. Confirmation times 7 launches through T64, 3 through
  T256 and 1 above. The total is divided by call count.
- For each shape, mode and pair, shuffle all twelve arms then reverse
  the order. The pair time is the geometric mean of those two event
  timings. stock_us, best_us and new_us are medians over the resulting
  three (pilot and compact), four (confirm) or eight (repeat) pairs. best_old is the
  minimum old median among all byte-compatible schedules. Ties use the
  first eligible tile in the fixed order 8s,16s,32s,32p,64s,64p.
- speedup and vs_best are median paired ratios, so dividing displayed
  median times can differ slightly. conservative takes the best old
  layout separately in every pair. saved_us is the median paired
  difference relative to dispatch. Summary tables report geometric
  means across cases with equal weights. They do not model request
  traffic. Timings near one event tick are noisy.

## Code generation audit

sass.py uses cuobjdump -sass and compares the instruction encodings of
each recurrence specialization in the complete original and proposed
CUDA objects. Binary object metadata is ignored. Use the disassembler
from the same CUDA toolkit, in particular CUDA 12.8 for SM70. Example
after extracting confirm above, from the confirm directory.

```sh
sm=86
defs=-DNINFERNO_WITHOUT_NVFP4
if [ "$sm" = 120a ]; then defs=-DNINFERNO_BUILD_ARCH_SPECIFIC; fi
for dir in . proposed; do
  out=stock
  if [ "$dir" = proposed ]; then out=head; fi
  nvcc -O3 -std=c++20 -rdc=false -DNDEBUG -arch=sm_"$sm" \
    -DNINFERNO_BUILD_ARCH="${sm%a}" "$defs" -Iinclude -Isrc \
    -c "$dir/src/ops/linear_attention/gated_delta_net/chunked/recurrence.cu" -o "$out.o"
done
python3 ../sass.py stock.o head.o "$sm"
nvcc -O3 -std=c++20 -rdc=false -DNDEBUG -arch=sm_"$sm" \
  -DNINFERNO_BUILD_ARCH="${sm%a}" "$defs" -Iinclude -Isrc -c race.cu -o timing.o
python3 ../audit.py "$sm" stock.o head.o timing.o
```

Local codegen reports use Windows CUDA 12.8.93 for SM70/75/86/89
and CUDA 13.4.59 for SM120a. Device trial logs use Linux. The second check compares the instrumented FP16 arms to the full
production objects for SM86 and later. Host toolchain
differences can change the instruction schedule. The full in-tree
operation suite is separate and is not included in this replay.
