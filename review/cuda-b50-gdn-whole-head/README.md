Run python3 verify.py here to validate the archived data and reproduce cells.csv.
Extract replay.tgz and copy kits/ beside its contents for the original file layout. The following
instructions refer to the extracted files.

# A complete GDN value head in one CTA

## What is measured

The production operation is gated_delta_net_mix_record. Its callers pass
projected BF16 rows, replay slots, FP16 recurrent state and convolution
history for a speculative verification. The Qwen4 35B geometry uses
16 key heads and 32 value heads, with the sigmoid gate. The matching
SiLU geometries are 16/32 for Qwen3.6 35B and 16/48 for Qwen3.8 27B.
See src/models/qwen3_5/execution/text.cpp around the RecordForReplay
branch, and docs/maintainer/qwen4-model.md. Cases with side drafts,
other state storage and longer chains retain the previous launch.
The Qwen4 MTP block has sparse attention and is not one of the 30 trunk
GDN layers. Whether the launch is selected depends on the active shape
and replay mode.

The operands here are generated with fixed random seeds. No model is
loaded. The timings exclude projection, weight walk, committing the
accepted tokens, other layer operations and the server. They use plain
graph launches of each mixer kernel. The independent public verification
covers eager and captured launches and programmatic dependency on a
synthetic input producer where supported. It does not time the overlap
of a real projection and the mixer. The 30-call budget in the draft is
an arithmetic estimate with no overlap. It is not a served speedup.

Baseline 280cc6def4c02469bb7ab1a3a7a26369eb8f0642. None of the included
source paths changed by d95532225401be5d3395df3814a50f2bb01847a7.
The files under kits/ are immutable self-contained inputs. The screen
sources include each prediction. review.patch contains the operation
change, PDL read audit rule and in-tree test. The tests in the public
and confirm kits include the exact production mixer.cu and mixer.cuh.

## Reproduce the tables without a GPU

Use Python 3.10 or later. Run from this directory.

```sh
sha256sum --quiet -c SHA256SUMS
python3 verify.py
```

This verifies all inner and outer hashes and re-creates the CSV tables
and Markdown from the samples. The input generator uses libstdc++
std::mt19937 and std::shuffle. Exact time samples and shuffled order can
vary on a fresh machine. Each trial is followed by a trial in reverse
order. Within each pair, the time for an arm is the geometric mean.
The time reported per cell is the median pair time. Each throughput
ratio is the median of the paired time ratios, so it can differ slightly
from a quotient of the medians. Group rows use geometric means across
cells. Mean microseconds saved is the arithmetic mean of the per-cell
differences of median times. There is no weighting by traffic.

- cells.csv and results.md hold the independent trials. Each line in
  the CSV is one shape on one device at one cache condition. Preliminary
  results are in screens.csv and screens.md and excluded from the holdout.
- Base is the previous launcher policy in mixer.cu evaluated on the
  device's actual SM count. Best is the fastest old entry by median in
  that exact cell. The candidates are stock (generic), packed, and
  packedhead (the original short entry, legal only through T4).
  All ratios report throughput. speed is head vs base, vsbest compares
  with best and vsall pessimistically takes the fastest old entry in
  every timing pair. The short column is empty for T5–8.
- Cold is an eight-layer graph using non-overlapping device buffers for
  the states, activations, weights, records and scratch. A scrub kernel
  overwrites max(128 MiB, twice L2) before each graph, outside the timer.
  Cold describes this protocol and does not guarantee every line missed.
  Warm runs the same graph with one layer repeatedly, primed immediately
  before the six timed launches. Event times are divided by call count.
- gate=2 is SiLU, gate=3 sigmoid. q and h are Q/K and V head counts, b
  and w the batch and sequence width, u=1 means shortened, sometimes
  empty rows. The forced baseline and each alternate check replay key,
  value, gate and output bytes, untouched padding and guards. The heads
  kernel leaves query, key, inverse and recurrent scratch untouched.
  Their post-call contents are undefined in the public API. The pilot
  also includes full_trace, which publishes all of them for comparison.
- Pilot full is a standalone implementation with a single late norm load.
  Early adds a fourth warp per token for gate inputs or carries those
  inputs in registers. The production version uses the existing
  MixRecurrence template with a larger shared stage. It keeps the simple
  late loads, avoiding extra shared memory and retaining the warm results.
- checks.csv verifies the public operation's routing, two input sets,
  ticket page and plain arena, eager and captured graphs with a producer,
  key, value, gate and output bytes, state preservation, aliases, tickets
  and canaries. The kit supplies device properties from the CUDA runtime
  through a small test adapter. Neither the old implementation nor this
  replay is an independent mathematical oracle. The in-tree operation
  test separately compares with convolution, direct recurrence and
  normalization over each sequence and with its replay fold.

## Replay on a GPU

Use a Linux CUDA environment, one device and a compatible compiler.
Set sm to 86, 89 or 120a. CUDA 12.8.93 and 13.4.59 were used. Each
compiler.txt records the run's version. Save each run in a fresh directory.

```sh
sm=89
for phase in pilot early confirm public
do
  mkdir "$phase"
  tar -xzf "kits/$phase.tgz" -C "$phase"
done
(cd pilot && bash run.sh "$sm" 8 98297 >run.csv 2>test.log)
(cd early && bash run.sh "$sm" 8 98467 >run.csv 2>test.log)
(cd confirm && bash run.sh "$sm" 8 98569 >run.csv 2>test.log)
(cd public && bash run.sh "$sm" >run.csv 2>test.log)
```

## Audit the production instruction streams

The following example assumes a clean repo at the pinned baseline and
the above extraction under confirm. These are translation-unit checks,
independent of the timing harness. Use the same toolkit for both objects.

```sh
repo=/path/to/clean/checkout
sm=89
defines=-DNINFERNO_WITHOUT_NVFP4
if [ "$sm" = 120a ]; then defines=-DNINFERNO_BUILD_ARCH_SPECIFIC; fi
for dir in "$repo" confirm; do
  out=prior
  if [ "$dir" = confirm ]; then out=head; fi
  nvcc -O3 -std=c++20 -rdc=false -DNDEBUG -arch=sm_"$sm" \
    -DNINFERNO_BUILD_ARCH="${sm%a}" "$defines" -I"$dir/include" -I"$dir/src" \
    -c "$dir/src/ops/linear_attention/gated_delta_net/mixer.cu" -o "$out.o"
done
python3 sass.py prior.o head.o
# On sm120a, with c++filt available
python3 "$repo/tools/pdl_sass_audit.py" --objects head.o --allow confirm/tools/pdl_prewait_loads.txt --list
```

audit.log records local compilation checks on Windows. The ordered
instruction words from cuobjdump -sass are compared by original mangled
name, ignoring source-line and debug information. SM70 and SM75 are
compile checks only. The new launch is excluded there.
