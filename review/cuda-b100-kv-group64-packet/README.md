# D256 INT8 G64 full-cache append

Source base `3a461a21d015054f7bc0265b35ed5e52ac751239`.
Read [the per-GPU and shape results](results.md) and [all cells](cells.csv).
Use the **gfinal** runs for claims about the proposed code. The other
stages explain the design. Prediction files at this level precede their
respective tests.

## Dispatch and controls

Four contiguous groups of eight lanes each own a 64-element K group and a
64-element V group. Three lane XORs share each maximum. K still runs the
ordered H256 butterfly. V stays unrotated. Quantization still consumes
the existing represented scales. Current two-warp, eight-warp and page
schedules remain intact. Each row has 256 elements. K and V aligned to
16 bytes and both code planes aligned to eight therefore cover every
packet, including the last row of a physical page. A misaligned base
selects the unmodified scalar body for the entire call.

- `g64` screens contiguous lanes (`lane`), explicit signed FMA (`fma`)
  and a masked integer reduction (`mask`). The lane mapping was selected.
- `gproof` compares an earlier device-side scalar fallback for displaced
  addresses. Its offset rows included losses beyond 12% vs dispatch.
  In this stage `out` rows still ran the earlier kernel.
- `gfinal` compares the guarded version at a fresh seed to `two`,
  `fill` and, for B1 H2, `page`. `lane` is the real schedule and
  contains the stock bypass for displaced pointers. The harness asserts
  the predicate with the actual four device addresses. It also displaces
  K, V, K codes and V codes one at a time in untimed edge checks.

The original dispatcher uses `page` at B1 H2 T>=128. For the other cases
it uses `two` at H*T>=8 and H*T*B<=2*SMs and `fill` elsewhere. Eligible
means aligned. K8V4, NVFP4 and prefix D128 do not use this new code.

These are standalone full-cache writes with generated input. The attention
launch in `src/ops/softmax_attention/dense/causal_cache/int8/launch.cu`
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
  ordered H256 transform and per-group extrema and rounded scales, followed by scalar INT8 encoding.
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
bash reproduce.sh gfinal 89 > fresh.csv 2> fresh.log
bash reproduce.sh gfinal 120a pinned > fresh120.csv 2> fresh120.log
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
