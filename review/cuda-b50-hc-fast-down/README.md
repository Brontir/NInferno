# Qwen4 HC Down on SM8x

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
# sub.tgz
bash run.sh "$ARCH" 1616519 36 >run.csv 2>test.log
# release.tgz
bash run.sh "$ARCH" 1856471 36 >run.csv 2>test.log
```

The sub and release kits require SM8x. The previous screen kits
also run on SM120. No model files or server access are included.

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
- `sub` and `release` compare the #2415 production dispatch
  (`cc0fca3f2`) and the paired specialization over 84 mixes at
  T1–8, T12 and T16. In `stock.cuh` the original Down stage,
  kernel and launch function are renamed `OldStage`,
  `down_original` and `original`. The proposed launch retains
  the production names. Only the host driver and entry points are
  replaced. Each full chain invokes the launchers and checks the
  chosen kernels. The isolated test launches their Down grids
  directly. Each timed mix has separate partial storage. A separate
  replay reuses one scratch buffer across all layers. Negative
  layout and hidden size captures check that ordinary kernels
  still launch. These invalid-shape probes are never replayed.
- `sub` is an earlier integration where a local variable holding
  the number of slices changed the instruction scheduling of the
  fallback kernels. `release` kept the slice count inside the
  original expressions, preserving each existing encoding in
  the local compiler check. The paired kernel matched across
  both builds. Keep the two seeds separate for analysis.
- `route` is the baseline. `w4`, `w8` and `w16` force 4, 8 or 16
  warps per CTA on the old algorithm. Two-tile kernels omit w4.
  `pair` uses the candidate dispatch and is deliberately unchanged
  at T12 and T16.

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

## Local compiler check

Rebuild the CUDA objects using Windows MSVC 2022 and CUDA 13.4.59
with the same host preprocessor settings. GPU timing used the Linux
12.8.93 toolkit. Object hashes are specific to compiler and flags.

Columns in `sass/*.table` are the kernel template, instruction count,
SHA-256 of concatenated hexadecimal instruction words, static local
load count, and static CALL count. The comparison strips the anonymous
namespace prefix and the added false template default on ordinary
Down kernels. Both baseline and release have 171 identical kernels
on SM86, 171 on SM89 and 131 on SM120a. One new kernel on each SM8x
matches the kit. It contains one static CALL, zero local loads and
no ptxas stack or spills. Device attributes on timed runs independently
report zero local memory and 155 registers.

Run `python3 sass_check.py original86.obj subfinal86.obj release86.obj`
or pass the other object names. `original86`, `original89` and
`base2415` are the unmodified production sources for SM86, SM89
and SM120a. `subfinal86`, `subfinal89` and `subfinal120` are
the patched production objects. `sub86`, `sub89`, `release86`
and `release89` use `up.cu` in their respective kits.
Example flags are given below. Run the compiler from the source
root for production and from the kit for the harness. Set KIT
to the unpacked kit and change the architecture flags together
for SM89 or SM120a. The latter uses `NINFERNO_BUILD_ARCH_SPECIFIC`
in place of `NINFERNO_WITHOUT_NVFP4`.

```bash
flags=(-Xcompiler=/Zc:preprocessor -std=c++20 -O3 -DNDEBUG -lineinfo -arch=sm_86
       -DNINFERNO_BUILD_ARCH=86 '-DNINFERNO_BUILD_ARCH_LABEL="86"'
       -DNINFERNO_WITHOUT_NVFP4 -Xptxas=-v -Iinclude -Isrc -I"$KIT/generated" -rdc=false)
nvcc "${flags[@]}" -c src/ops/qwen4_hc/int8_mix.cu -o subfinal86.obj
nvcc "${flags[@]}" -c up.cu -o release86.obj
```
