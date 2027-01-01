# Smaller blocks for the BF16 head's row list

Run `python3 verify.py > rebuilt.csv` with Python 3.10+ and compare to cells.csv.
The script checks each source manifest, the full grid of inputs, per-run
validation messages, all timing arms and both directions of every sample.

## Reproduction

Unpack each kit separately. With CUDA 12.8.93, use `bash run.sh 86 13 51883 > run.csv 2> test.log`
for qmarkrdc on SM86. Use 89 on SM89. With CUDA 13.4.59 use 120a and the qmark
kit on Blackwell. The GPU version outside test.log is the base image. A 13.4.59
override is logged in test.log on the Blackwell runs. pipe selects the same build
settings automatically, with arguments 13 51881 after the architecture.

- qmark and qmarkrdc. Standalone head_mark_kernel with its helpers and both exact
  block geometries. Each forward pair starts with a random permutation and the
  second pair reverses it. Reinitialize counts and logits ahead of the event.
  Compare sorted kept sets, count, absence of duplicates, range and every
  overwritten BF16. The order of block reservations in the list can differ,
  including between runs of the original kernel.
- Full-size tests have 151936, 196608, 248320 or 262144 rows. Generated values
  and thresholds vary retained density by mode. The 32840-row tests use an
  empty retained set or arbitrary bit patterns with NaNs. They exercise the
  final partial block, and appear separately in cells.csv. Domain padding
  varies from zero to eight rows. The timing summary excludes these small tests.
- pipe. A separate complete file per arm, before and after the change. Verify
  all final logit bits, seed words, round state, bars and norms. Use the actual
  builder on generated BF16 weights, three K dimensions, eight T widths and
  five read modes. The graph clears the round state on every call. Fixed
  four-warp BF16 order with one rank. Both arms use the original seed scan
  and copy. No end-to-end inference measurements.
- Each cell reports the medians of both event times and of the paired speed
  ratios over 13 samples. Each arm's two directions are combined by geometric
  mean before division. Geometric means of cell ratios are used for aggregates.

## Earlier screens

| Kit | Arguments after architecture | Scope |
|---|---|---|
| mark | 7 10573 | Six launches per event, alternate stripes and warp compaction |
| marks | 7 51507 | One launch per event, four densities, warp vs block reservations |
| mini or minirdc | 7 51721 | 12 arms, 32 to 256 threads and 2, 4 or 8 rows per lane |

The first two use whole-program compilation. mini uses relocatable code on
SM86 and SM89 (minirdc kit), whole-program on SM120a. Three early 5080,
4090 and 3090 runs used mark. The first 3090 four-row variant at T17–32
missed 5% with the old 256-thread blocks. The last experiment selected
the same 128 threads and four rows on all boards. No code makes a timing
choice at runtime. Stock is arm 0 throughout. The kit sources specify all arms.
