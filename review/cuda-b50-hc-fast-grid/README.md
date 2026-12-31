# Qwen4 HC Down grid overlap

Run `python3 verify.py --check` from this directory with Python 3.10+
and optimization off. To rebuild the table in Bash, run
`python3 verify.py >cells.csv`. The verifier checks the complete
source manifests, model hashes, SASS tables, sample coverage, launch
parameters, edge counts and pair order without executing kit code.

## Reproduce the GPU runs

Each kit is a standalone CUDA source subset. Unpack each into a clean
directory. Supply the following raw tensor concatenations from
`unsloth/Qwen4-35B-A3B-GGUF`, UD-IQ3_XXS, revision
`e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda`. For each file, take
blocks 0, 1, 20, 39 in this order and in each block take attention
(`attn`) followed by FFN (`ffn`) for `branch`. Skip headers and padding.
The script checks SHA-256 before building. No weights are included.

| File | Tensor name | Bytes per tensor |
|---|---|---:|
| up.q8 | `blk.<i>.hc_<branch>_up.weight` | 2,228,224 |
| down.q8 | `blk.<i>.hc_<branch>_down_inject.weight` | 2,263,040 |
| norm.f32 | `blk.<i>.hc_<branch>_norm.weight` | 32,768 |

Copy the two files `kits/fetch_public.py` and `kits/manifest.json` into each unpacked kit
and run `python3 fetch_public.py` there to reconstruct the three local inputs.

Use CUDA 12.8.93 and one visible GPU. Run in each unpacked kit.
Set `ARCH=86` for RTX 30, `ARCH=89` for RTX 40 or `ARCH=120a`
for RTX 50.

```bash
# screen.tgz
bash run.sh "$ARCH" 151171 20 >run.csv 2>test.log
# warp.tgz
bash run.sh "$ARCH" 536411 20 >run.csv 2>test.log
# grid.tgz
bash run.sh "$ARCH" 439135 36 >run.csv 2>test.log
# grid.tgz in a fresh directory for repeat
bash run.sh "$ARCH" 996133 36 >run.csv 2>test.log
```

Each test loads real Q8_0 pairs as RowSplit codes and scales and
cycles all eight pairs through independent weight addresses.
Residual, inject and block outputs are generated. `down` times only
the first projection with independent inputs. `chain` times the
whole mix and passes residual and inject from mix to mix. It uses
a fresh block output for each mix. No attention or FFN executes.
For every variant compare Down partials and square sums byte for
byte with the production reference. The chain also checks the
guarded FP32 residual and inject and BF16 mixed results.
Captured Down pointers, grids and all programmatic edges are
checked on SM120. Earlier chips must have zero programmatic edges.

## Experiments

- `screen` and `warp` probe 83 mixes for T1–8. They used
  `7361a6e0b` which has the same Down and the same T2+ execution
  as #2415. Only SM120 T1 has a different Up. These timing
  samples are exploratory and excluded from the final table.
  `fixed` specializes one slice per CTA and unrolls the K loop.
  `banks` adds a register exchange and two independent tile banks.
  `direct` reads gamma directly. Each suffix gives the warp count.
- `warp` additionally assigns a complete 512-channel tile to one
  warp. `s` uses shared gamma, `d` direct gamma and `p` direct
  gamma with staggered weights. The local `report.py` in that
  kit compares the new variants to the preceding screen arms too.
  For consistency the combined `cells.csv` uses the original
  kernels only as controls in every stage.
- `grid` compares #2415 (`cc0fca3f2`) and the patch on 84 mixes
  at widths 1–8, 12 and 16. In `stock.cuh` the original production
  launcher is named `original`. The grid launcher is the proposed
  `launch`. Both use the same device kernels. The isolated test
  launches the expected Down grids directly. The full chain invokes
  the two launchers and verifies their selected grids. Timed calls
  have separate partial workspaces. An additional correctness replay
  reuses one scratch buffer across all mixes and checks the outputs
  against the independent-buffer baseline. Three SM120 capture-only
  checks exercise other row counts, other hidden widths and T5
  with a forced four-band request.
- `route` is the baseline. `w4`, `w8` and `w16` force 4, 8 or 16
  warps per CTA, giving four, two or one bands. Two-tile kernels
  do not offer four bands. `grid` chooses an existing kernel.
  The expected result where the choice changes is parity with
  `w8`. The relevant improvement is over `route`.

## Reading the numbers

Scrub at least twice the L2 size before each measurement. Each CUDA
event covers one entire graph. Divide by the graph depth, shuffle
arm order, reverse on the next turn and take the mean of both
measurements. The summary uses medians of those means. `best` is
the control with the lowest median. Ratios and microseconds saved
are medians of within-pair ratios and differences. `over5` and
`over_quarter_us` count pairs reaching 1.05× and 0.25 µs saved
respectively against `route`. Multiplying by the depth gives time
in this replay only. The results do not establish served throughput.

## SASS and PDL

The recorded SASS checks used Windows CUDA 13.4.59 and MSVC 2022.
`base2415` is the #2415 production source. `production` is that
version with the grid patch. `grid120` uses the final kit. Each
line gives kernel name, instruction count, SHA-256 of concatenated
hexadecimal instruction words and parameter offsets read before
the wait. A dash means no such loads. CUDA compiler or platform
changes may change hashes. These are local build checks, separate
from GPU timings.

To repeat, build one object at a time with the same toolkit. In the
example below set `KIT` to the unpacked grid kit, `SRC` to the production
checkout and `OUT` to the object name above plus `.o`. Use the VS host
flag `-Xcompiler=/Zc:preprocessor` on Windows.

```bash
flags=(-std=c++20 -O3 -DNDEBUG -lineinfo -arch=sm_120a -rdc=false
       -DNINFERNO_BUILD_ARCH=120 '-DNINFERNO_BUILD_ARCH_LABEL="120"'
       -DNINFERNO_BUILD_ARCH_SPECIFIC -Xptxas=-v -I"$KIT/generated")
nvcc "${flags[@]}" -I"$SRC/include" -I"$SRC/src" -c "$SRC/src/ops/qwen4_hc/int8_mix.cu" -o "$OUT"
nvcc "${flags[@]}" -I"$KIT/include" -I"$KIT/src" -c "$KIT/up.cu" -o grid120.o
python3 sass_check.py "$SRC" production.o grid120.o
```

The optional script loads `tools/pdl_sass_audit.py` from the trusted
checkout and its existing `tools/pdl_prewait_loads.txt`. It normalizes
the anonymous namespace spelling from `cu++filt`. No exception is added.

## Coverage and exclusions

Negative controls include RTX 4070 Ti and 5060 Ti
and unchanged T5–8, T12 and T16. Their paired ratios range from
0.993× to 1.006×. No RTX 5090 timings were available at packaging. Two 5090 attempts stopped during the model checksum
step before any measurements. Both seeds are included separately.
