# D256 FP8 E4M3 full-cache append

Source base `3a461a21d015054f7bc0265b35ed5e52ac751239`.
Read [the per-GPU and shape results](results.md) and [all cells](cells.csv).
Use the **fproof** runs for claims about the proposed code. The other
stages explain the design. Prediction files at this level precede their
respective tests.

## Dispatch and controls

The new schedule distributes the same token-head warp over two-warp CTAs.
No change to the row arithmetic, FP8 codec, precision, represented scales
or cache layout. B1 H2 T>=128 keeps the prior `page` grid first.
Elsewhere the old `fill` launch uses eight warps per CTA. Eligibility
requires H*T>=8 and H*T*B<=2*SMs, hence at most one two-warp CTA per
SM on average. This is the existing INT8 occupancy rule. The static
upper bound on block size stays at 256 for both specializations.

- `e4` screens a packetized split K and V grid, combined packet loads,
  native conversions and explicit signed FMA. See individual timings.
- `e4grid` isolates `two` (same warp math at 64 threads), `split`
  (K and V use separate CTAs), `pair` (neighbor warps) and `pack`
  (packetized split). The two-warp schedule won against both stock controls
  across the full selected screen.
- `fproof` runs the chosen schedule as `actual`. `fill` and `page` are
  the exact previous controls and `split` remains as an experimental arm.
  Splitting K and V is about another 9% faster on the two Ampere boards
  and less consistent elsewhere. This branch reuses the established
  two-warp occupancy policy without duplicating the row encoder. It does
  not claim to be the fastest possible schedule.

The new single-token and two-token boundary tests also require guarding
the host test fixture's token 1 and 2 stores by length. The earlier test
fixture assumed at least three tokens. Production buffers did not change.

These are standalone full-cache writes with generated input. The attention
launch in `src/ops/softmax_attention/dense/causal_cache/fp8/launch.cu`
uses `kv_cache_append_batch_launch` on the separate prompt and parallel
grouped paths. A grouped attention kernel can fuse appends at widths
through eight. Gains on separate appends at those widths do not transfer
to the fused path. The T>8 slice is broken out. There is no model,
full attention or serving throughput measurement in this packet.

## Method and coverage

- Final comparison includes two and four KV heads. Mode 0 is direct B1,
  mode 1 uses selected table rows at B1 and B3, mode 2 uses selected rows
  with valid counts at B1 and B4. The table maps to shuffled physical
  pages. Calls exercise the dynamic upper threshold and its neighbor,
  T17, T127/128/129, direct T1024 and T4096, and offsets at T17/T129.
  See `verify.py` for the full, deduplicated shape set. `pad` denotes
  displacement by one BF16 element and one byte on both code outputs.
- Deterministic BF16 inputs in [-2,2] and eight rotating buffer addresses
  in final timings. CUDA events bracket warmed CUDA graphs with 32 calls
  at B*T<=64, 16 through 512, and eight thereafter. This need not evict L2.
  Timings exclude allocation, planning, CPU guards and graph capture.
- Each of 11 cycles shuffles the arms then repeats in reverse. Average
  each pair per arm. Report independent medians of times and speedups.
  The latter are 100*(control/target - 1) per pair. Forced best picks
  the minimum applicable stock arm inside each pair, even allowing the
  page grid outside its chosen width. `trial_pct` also admits unshipped
  alternatives. Group summaries weight cells equally. The pilots and raw T4096 cases
  are retained. The final bypass rows measure the
  same instructions and expose timing scatter.
- Every arm writes guarded, prefilled code and scale buffers. Compare
  the entire four planes byte for byte with the original kernel including
  untouched and invalid rows. Separate cases cover all BF16 bit patterns,
  signed zeros, sparse tiny values, clipped valid counts and shifted
  addresses. Independent scalar CPU replay at T17 and T129 checks the
  ordered H256 transform and a scalar FP8 nearest-even search over the finite values and saturation.
  The first exploratory generators used a signed product in the exceptional
  input pattern. Treat those diagnostics as exploratory. The final generator
  uses unsigned arithmetic. No tolerance or accuracy tradeoff is used.

## Reproduce

From this directory with Python 3.10+ and a checkout containing the source
base and the corresponding patch, run the following. Logs and raw inputs
are self-contained. No model or account access is needed.

```sh
sha256sum -c SHA256SUMS
python3 verify_source.py /path/to/branch
python3 verify.py > replay.csv
cmp replay.csv cells.csv
python3 summary.py > replay.md
cmp replay.md results.md
bash reproduce.sh fproof 89 > fresh.csv 2> fresh.log
bash reproduce.sh fproof 120a pinned > fresh120.csv 2> fresh120.log
```

`runs.json` records each kit, GPU, cycle count, seed and CUDA compiler.
`reproduce.sh` accepts any kit basename and 75, 86, 89 or 120a. CUDA
12.8.93 with relocatable device code was used on 86/89. On 120a we
used CUDA 13.4.59 with whole-program device compilation. `pinned`
downloads and checks public NVIDIA compiler wheels in the temporary
directory using `cuda134/pins.json`. Omit it for an installed toolkit.
See `run.sh` in each kit for full release flags. The executable emits
times only after the oracles agree, with a final equality marker on stderr.
Each rerun uses its own temporary directory. Fresh timings will vary.

## Device-code audit

On Windows with the host compiler environment loaded, use
`python -B words.py /path/to/branch 75 86 89` with CUDA 12.8.93 and
`python -B words.py /path/to/branch 120a` with CUDA 13.4.59. The included
registry fragment supplies the generated include. `windows.csv` records
per-entry SHA-256 and length of ELF device .text before linking for
stock vs harness, branch vs harness, bypass vs stock and unaffected
kernels, including the separate NVFP4 translation unit. These are local
compiler checks, separate from the Linux GPU results.

The INT8 G64 and FP8 two-warp proposals touch the same launcher. Both
patches can be composed by applying INT8 first and FP8 with
`git apply --index --3way`. With these same Windows toolkits and both
changes present, `python -B combined.py /path/to/combined 89` checks
this packet's selected and fallback entries against the individual
compilation in `windows.csv`. Repeat for 75, 86 and 120a. Both sets
matched all 58 combined entries on each of the four targets.
