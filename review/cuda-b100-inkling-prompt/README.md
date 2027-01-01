# Inkling 2 prompt attention

Base `67c01e1615794364271e4882c80ebf664e36d1f8` includes #2493 and #2510.
Read `results.md` for the grouped tables and `cells.csv` for every cell.
`runs.json` records study, GPU, turns, seed and Linux CUDA compiler in that order.
`samples` contains the raw times, arm order, resource use and checks.
The archive contains sources and manifests only for the public inputs.

## What changes

The Inkling 2 program's non-invariant prefill calls `inkling2_attention`.
The prompt path checks at least 32 tokens, D128, 16 relative channels and
SM75 or higher. Where 128 rows fit and `ceil(T*G/128)*Hkv*B >= SM count`,
eight warps run the wide tile. Mini uses 24/8 heads (G=3), hence 768 CTAs
at T4096 B1. The 64-row tile handles smaller grids and targets where the
wide tile cannot fit. Invariant attention and decode are separate.

Four threads per key collectively fetch K and V in 16-byte pieces.
The wide kernel converts BF16 to the same half values as they land and
holds two pairs of 64-key tiles in shared memory plus a future pair in registers. Two
32-key bias strips replace a 64-key strip per warp. Shared storage rises
from 68 to 84 KiB, or 72 to 88 KiB at G=1. The steady loop needs one CTA
meeting per turn and saves a shared read and rewrite of both planes.
There is no new workspace or launch. Masked rows still get zero and all
products, FP32 biases, sinks, ordered reduction and stores retain the
existing fast mathematics. Byte equivalence is relative to that path.

## Experiments

- `kit` screens two half-strip variants, two variants with a compact full
  strip restricted to G=3, and both stock shapes. The suffix `_ahead`
  adds the lookahead in registers. The winner uses the half strip with
  lookahead, which also accommodates G=1,2,4. The pilot uses sliding
  bias layer 0. Global bias always comes from layer 17.
- `proof` moves to full production templates, uses held-out sliding bias
  layer 14 and exercises 50 cases per GPU. `proof2` is the final source
  with original addresses and key tests retained in the four-warp tile.
  Only the candidate header changes between these kits. Both measure
  18 eligible cases each, with shuffled order in each of 11 turns.
  The three additional head ratios at T4096 after 12288 are coverage
  tests. Mini uses G=3. The four-board series described in the proposal
  comprises RTX 4070 Ti, 4080 SUPER, 5070 Ti and 5080. The final tables
  include subsequent Ampere measurements.
- `abba` repeats the final kernels on Mini at T4096, prior lengths
  0, 12288 and 28672, for global and sliding calls. Five cycles each
  run 64, 128, candidate, candidate, 128, 64. Use each arm's mean in a
  cycle before comparing. The earlier series records RTX 3090, 4060 Ti,
  4080 SUPER and 5080. The final tables also include RTX 5070 Ti.

Each arm runs a complete attention kernel. CUDA events exclude a 128 MiB
scrub before each arm, cache construction and the remainder of prefill.
The proof harness checks full output bytes and a 128-element end guard before
timing, finite reference values, and the 128-row grid criterion. The proof
tests include reversed batch bindings, shuffled global cache pages,
sliding window 1024 with a 5119-slot ring, ragged tails and B=2. Q, K, V,
relative queries and sinks are generated. Only the two FP32 bias tensors
per study are actual GGUF values. The new project test exercises a large
enough grid through public dispatch with an independent mathematical
reference.

The primary gain is 100 times the median paired ratio minus 100. Choose
the stock shape with lower median duration per cell. Also report the
deployed shape, a fresh minimum per turn and counts of winning turns.
Absolute durations are medians, so their ratio can differ slightly.
A visit estimate weights global by 8 and sliding by 40 within a turn.
It bounds the opportunity within attention at that shape. No complete
checkpoint throughput, TTFT or serving claim is derived here.

## Offline verification

```sh
sha256sum --quiet -c SHA256SUMS
python3 -B verify.py >replay.csv
cmp cells.csv replay.csv
python3 -B summary.py >replay.md
cmp results.md replay.md
```

`windows.csv` records 104 device text comparisons on Windows. The 80
paired stock/isolated and proposed/isolated comparisons cover SM86,89
under CUDA 12.8.93 and SM86,89,120a under 13.4.59. All 24 fallback
comparisons also include SM75 under 12.8.93. SM75 has compile coverage
only. Recreate with the corresponding nvcc, host compiler, cuobjdump and
a patched checkout containing the base commit in its local Git history.

```sh
python3 -B words.py /path/to/checkout 75 86 89 >words12.csv
python3 -B words.py /path/to/checkout 86 89 120a >words13.csv
```

## Re-run on Linux

This example measures `proof2` on SM89 with CUDA 12.8.93. The fetcher
checks the pinned public revision, Content-Range, exact length, SHA-256
and finiteness of both 65536-byte ranges from Inkling-2-Mini-UD-IQ3_XXS.
It needs no credentials. For the pilot substitute `headers/public`.
Use a fresh extraction directory for each kit.

```sh
mkdir work
tar -xzf kits/proof2.tgz -C work
cp headers/public14/{manifest.json,fetch_public.py} work/
python3 work/fetch_public.py
bash work/run.sh 89 11 592399 >work/run.csv 2>work/test.log
```

For RTX 30 use 86. For RTX 50 use 120a and CUDA 13.4.59. On a
compatible Linux host the following optional wrapper installs only the
pinned toolchain into the extraction directory and records compiler
metadata. Use the matching turn count and seed from `runs.json`.

```sh
cp cuda134/{new.sh,pins.json,setup.py} work/
(cd work && bash new.sh 120a 11 592399 >run.csv 2>test.log)
```
