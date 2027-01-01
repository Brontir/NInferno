# Gemma 4 vision residual and normalization

The production table is `Pitch confirmation / pair`. It includes both final residual-only and normal residual-plus-next-norm calls. The D1152 rows correspond to the Gemma 4 31B visual tower shape. Inputs are generated BF16 arrays.

## Reproduce the tables

In this directory with Python 3.10+ and the proposed checkout including git history, run these checks.

```sh
sha256sum -c SHA256SUMS
python3 verify_source.py /path/to/checkout
python3 verify.py > replay.csv
cmp cells.csv replay.csv
python3 summary.py > replay.md
cmp results.md replay.md
```

`verify_source.py` compares source, the host predicate and ELF checks to `ed4406f4e65e5543b89f468d46144db6d899b633`. The GPU measurements started on `0d77e5400`. The operation and kernel sources are identical in the two bases. Both the original and the proposed full translation units were checked locally against the integration base. `windows.csv` stores the pre-link .text sizes and SHA-256 digests, with separate rows for the original controls, candidate and unchanged fallbacks.

## Fresh CUDA runs

Use the architecture matching the GPU. The optional `pinned` argument for 120a downloads the x86-64 Linux toolchain from the URLs in `cuda134/pins.json` into the per-run temporary directory and checks SHA-256 before extraction. No weights or account access are needed.

```sh
bash reproduce.sh vision 86 > first.csv 2> first.log
bash reproduce.sh rotate 89 > streams.csv 2> streams.log
bash reproduce.sh aligned 120a pinned > final.csv 2> final.log
```

Measured Linux builds used CUDA 12.8.93 with `-rdc=true` on SM86 and SM89 and 13.4.59 with `-rdc=false` on SM120a, C++20, `-O3 -lineinfo -DNDEBUG`. `runs.json` carries the exact per-kit seeds, cycle counts and compiler versions. `samples` holds all raw data. All kits include `prediction.md` and source hash lists. For each pre-link comparison use nvcc and cuobjdump in a configured compiler environment. Versions and RDC settings match Linux. Timing on SM75, when present, is a forced control only.

```sh
# CUDA 12.8.93
python3 words.py /path/to/checkout 75 86 89 > audit12.csv
# CUDA 13.4.59
python3 words.py /path/to/checkout 120a > audit13.csv
```

Each timing round first shuffles the operators, then runs the reverse order too. Average the two per-call samples per operator before comparison. The cell gain is the median paired ratio minus one, positive if the new kernel is faster. A row in `results.md` takes separate medians of cell times and cell gains. A tie is possible at event resolution. All cells carry equal weight. `alternate_pct` uses the fastest other experiment per pair. No whole-model timing or real image data is included.

## Scope of the calls

The image encoder makes this update twice per layer, after attention and after the feed-forward projection. The last update skips the next normalization. The engine already has a fused implementation. It launches `vision_norm_kernel` with 256 workers and two or three passes in these widths. The older whole-stripe work changed the scale path and left vision on this original kernel.

Use `pair` only for native BF16 hardware, D512 to D1280 at multiples of 64 and at most 1,048,576 values per plane. The original validator remains in force. The SM column in the CSV maps each tested desktop GPU series to its CUDA target. Turing lacks native BF16, so any such tests are forced controls. At D1152, 30 by 30 patches qualify, 36 by 36 and 48 by 48 keep the existing kernel. The published timing packets launch the forced alternatives too. `Kept stock` therefore reports what would happen if the change were applied outside the rule. Repeat cards are shown separately.

1. `vision` screens a single-barrier 256-thread reduction, 128 physical threads with two virtual workers and a 64-thread variant.
2. `packed` adds native BF16 pair addition. The branch is rounded to BF16 before the residual in all variants. Neither FP32 RMS square accumulation changes.
3. `narrow` compares the 256-thread packed version, the 128-thread coarse loop and the proposed three to six pair iterations. Inputs are reused across graph calls.
4. `rotate` gives each graph eight distinct branch arrays and eight post and next gains, with a persistent residual and a reused output. The 4090 showed a real downside at large widths and patch counts. This motivated the size limit.
5. `bound` repeats the rotating experiment with a new seed, new patch grids and both sides of the limit at each width. It forces the experiments on 2304 patches too. `pair` keeps only the last stripe conditional and is instantiated with three to five iterations in the patch.

6. `aligned` is the independent run after excluding widths with row pitch not divisible by 128 bytes. It covers each multiple of 64 from D512 through D1280 plus D898 and D1278 as forced controls, as well as both sides of the size cutoff. Main rows apply the final guard to all six packets. The first five are exploratory.

The aligned confirmation includes seven native BF16 GPUs, two separate repetitions and a forced Turing control. Requesting RTX 3060 and RTX 5060 Ti in the first confirmation produced no complete measurements on those boards. Earlier experiments include RTX 5060 Ti.

The harness resets the residual and output before timing each graph. Compare x and the normalized result including guards to the stock operator. The special-value sweep covers all BF16 encodings, odd pair tails, unchanged branch and gain inputs and the residual-only case. A separate 4,194,304-lane check compares native BF16 addition to rounding an FP32 sum. In finite arithmetic both BF16 operands fit exactly in FP32. Close exponents leave enough room for every significant bit. Exponents far enough apart for FP32 to drop bits make the smaller operand too small to affect BF16 rounding. The special-value check includes signs of zero, infinities and NaNs.

The 112 pre-link comparisons cover four stock controls, those four plus six enabled variants against the new unit, and fourteen untouched original entries at each of SM75, 86, 89 and 120a. The repository operation test compares the fused path to independent RMSNorm and residual kernels and includes D1152 with 910 and 911 patches.
