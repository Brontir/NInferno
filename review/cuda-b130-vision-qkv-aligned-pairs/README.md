# Gemma 4 vision QKV preparation

Use `Four rotating inputs / held` as the primary table. The D72 H16 rows match the Gemma 4 31B vision geometry. All Q, K, V inputs and gains are generated. Both real argument layouts are covered, three projections with contiguous rows and the three slices of a single wider projection.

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
bash reproduce.sh axial 86 > first.csv 2> first.log
bash reproduce.sh brace 89 > streams.csv 2> streams.log
bash reproduce.sh brace 120a pinned > final.csv 2> final.log
```

Measured Linux builds used CUDA 12.8.93 with `-rdc=true` on SM86 and SM89 and 13.4.59 with `-rdc=false` on SM120a, C++20, `-O3 -lineinfo -DNDEBUG`. `runs.json` carries the exact per-kit seeds, cycle counts and compiler versions. `samples` holds all raw data. All kits include `prediction.md` and source hash lists. For each pre-link comparison use nvcc and cuobjdump in a configured compiler environment. Versions and RDC settings match Linux. SM75 was compile-only.

```sh
# CUDA 12.8.93
python3 words.py /path/to/checkout 75 86 89 > audit12.csv
# CUDA 13.4.59
python3 words.py /path/to/checkout 120a > audit13.csv
```

Each timing round first shuffles the operators, then runs the reverse order too. Average the two per-call samples per operator before comparison. The cell gain is the median paired ratio minus one, positive if the new kernel is faster. A row in `results.md` takes separate medians of cell times and cell gains. A tie is possible at event resolution. All cells carry equal weight. `alternate_pct` uses the fastest other experiment per pair. No whole-model timing or real image data is included.

## Work and controls

Gemma 4's vision encoder calls this operator once per image layer immediately before packed attention. The benchmark uses its Q scale sqrt(D), BF16 activations and FP32 axial angles. It includes contiguous, packed and irregular strides, offset addresses, odd tails, all BF16 encodings and arbitrary int32 positions in the safety sweep. Byte checks cover Q, K, V and all output guards. The special cases also check the source, gains and positions against their original bits.

- `stock` runs one warp per projection for each of four heads. `generic` runs the pre-tile kernel. `forced` chooses the faster of these two per pair.
- `reload` combines the three projections on one warp and reloads the opposite rotary half. `held` keeps both halves in registers. `four` and `eight` also reuse a frequency across the two axes and use four or eight heads per block.
- `axial` compares all six variants over a fixed set of buffers. It exposed a regression at nine patches. A setup on an RTX 5080 in this first experiment lacked cuda_runtime.h and produced zero samples. The separate confirmation ran successfully on that GPU class.
- `brace` uses a fresh seed. Each graph rotates over four distinct input arrays, four gain sets and four output allocations. At least sixteen active head warps per SM are needed to select the new kernel. The primary rows include D64 H12 and D72 H16, plus D64 H7 and D72 H15 at the occupancy boundary and one patch either side. Each log records the SM count, used by `verify.py` to derive the admitted shapes. The bypass rows report forcing this candidate below the rule, where the actual launch remains stock.

Across SM75, 86, 89 and 120a, compare three old kernels against the original translation unit, the three old and two new ones against the patched unit, and the three original entries before and after the edit. The repository test adds D64 H12 P324 and D72 H15 P576 with a reference calculated independently.
