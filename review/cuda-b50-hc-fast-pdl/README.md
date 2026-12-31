# Qwen4 HC fast INT8 two-launch Combine on SM120

Use Python 3.10+ without optimization. Run `python3 verify.py --check`
to check the source manifests, model hashes, SASS tables, timing order,
arm sets, launch counts and CSV. To rebuild the table in Bash, run
`python3 verify.py >cells.csv`. The verifier does not execute archive
contents. The 17 successful runs include all timing samples. Two initial
5090 attempts stopped during input verification before any timing.
Their replacement runs are included.

## Reproduce the measurements

Each kit is a standalone CUDA source subset. Unpack each into a clean
directory. Supply the following raw tensor concatenations from
`unsloth/Qwen4-35B-A3B-GGUF`, UD-IQ3_XXS, revision
`e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda`. For each file, take
blocks 0, 1, 20, 39 in this order and in each block take attention
(`attn`) followed by FFN (`ffn`) for `branch`. Skip headers and padding.
The script checks SHA-256 before building. No weights are included. To reconstruct them, copy both
`kits/fetch_public.py` and `kits/manifest.json` into the unpacked
working directory and run `python3 fetch_public.py` there.

| File | Tensor name | Bytes per tensor |
|---|---|---:|
| up.q8 | `blk.<i>.hc_<branch>_up.weight` | 2,228,224 |
| down.q8 | `blk.<i>.hc_<branch>_down_inject.weight` | 2,263,040 |
| norm.f32 | `blk.<i>.hc_<branch>_norm.weight` | 32,768 |

Use a single visible SM120 GPU and Linux CUDA 12.8.93. Run each command in the
corresponding unpacked kit, keeping each output in its own directory.

```bash
# screen.tgz for screen and screen2
bash run.sh 120a 123653 20 >run.csv 2>test.log
# one.tgz
bash run.sh 120a 472103 24 >run.csv 2>test.log
# proof.tgz
bash run.sh 120a 758761 36 >run.csv 2>test.log
# final.tgz
bash run.sh 120a 1042733 36 >run.csv 2>test.log
```

The eight real Q8_0 pairs are unpacked to RowSplit codes and scales,
then repeated over 83 weight addresses. Activations are generated.
Each mix has its own partial buffer. In `up`, compute Down once outside
the timed graph and charge the middle reduction to Up whenever present.
In `chain`, run the whole mix, passing residual and inject to the next
mix with a fresh block output. No attention or FFN is timed. The graph
checks every edge for PDL. The final kit checks the Up kernel pointer and
launch size on each of 83 nodes, and does six additional capture-only
fallback checks for misaligned scales, wrong block count, wrong stride,
T9, H4096 and sliced H8192. Those synthetic graphs are never replayed.

Before timing, compare all guarded BF16 mixed, FP32 residual and inject
outputs byte for byte with the dispatch baseline. Compare the first
eight Up results against a scalar oracle using the same reduced inputs.
Residuals must be exact. BF16 mixed has tolerance 0.015625 plus 1% of
the reference magnitude. Protect the two inputs and scrub at least
twice the L2 size before each measurement. Each event interval covers
83 calls. Divide by 83 for microseconds per mix. Shuffle arm order and
reverse on the next turn. Average both observations in each pair and
take medians of times and within-pair speed ratios separately.
`over5` counts pairs at 1.05× or better against the best control.

## Arms

`route` is the production dispatch for the full chain, #2409
(`58d0d77c0`) through proof and #2415 (`b84c28c5b`) in final.
The SM120 kernels are identical between those baselines. The final
kit's `stock.cuh` puts both launchers in the same translation unit
with the old launcher named `original`. The `wave` chain calls the
proposed launcher. The isolated `up` graph calls the corresponding
kernels directly. `direct` launches the same control independently.
`alt` changes the number of Down bands from four to two or vice versa.
All three controls have the same isolated reduction and Up.
`best` selects the lowest median time among them per GPU, width and mode.

* `screen` and `screen2` include a second 5070 Ti run. `s` uses
  standalone reduction, `f` folds, then the warp count. `pre` triggers
  before the wait, `wait` after waiting, `stage` after staging and
  `alt` before waiting with alternate Down bands.
* `one` compares one and two rows per lane. Suffix 0 means the original
  shared-scale path, other numbers indicate warps with direct scales.
* `proof` tests T1 only with four slots for reduced statistics. Earlier
  exploratory folds could read unused slots in inactive warps. Their
  outputs are discarded. The final version avoids these reads entirely.
* `final` tests the submitted specialization with one slot. `wave`
  folds only T1. T2–8 deliberately compare the unchanged launchers.

## SASS and PDL

The recorded SASS checks used Windows CUDA 13.4.59 and MSVC 2022.
`base120` and `base2415` are unpatched #2409 and #2415.
`final2415` is patched production. `final` is the final kit object.
Columns in `sass/` are template name, instruction count, SHA-256 of
the concatenated hexadecimal instruction words, and parameter offsets
read before the wait. A dash means no such loads. CUDA compiler or
host platform changes may change hashes. These are local build checks,
separate from the GPU timing executions.

To repeat, build one object at a time with the same toolkit. In the
example below set `KIT` to the unpacked final kit, `SRC` to the production
checkout and `OUT` to the object name above plus `.o`. Use the VS host
flag `-Xcompiler=/Zc:preprocessor` on Windows.

```bash
flags=(-std=c++20 -O3 -DNDEBUG -lineinfo -arch=sm_120a -rdc=false
       -DNINFERNO_BUILD_ARCH=120 '-DNINFERNO_BUILD_ARCH_LABEL="120"'
       -DNINFERNO_BUILD_ARCH_SPECIFIC -Xptxas=-v -I"$KIT/generated")
nvcc "${flags[@]}" -I"$SRC/include" -I"$SRC/src" -c "$SRC/src/ops/qwen4_hc/int8_mix.cu" -o "$OUT"
nvcc "${flags[@]}" -I"$KIT/include" -I"$KIT/src" -c "$KIT/up.cu" -o final.o
python3 sass_check.py "$SRC" final2415.o final.o
```

The optional script loads `tools/pdl_sass_audit.py` from the trusted
checkout and its existing `tools/pdl_prewait_loads.txt`. It normalizes
the anonymous namespace spelling from `cu++filt`. No exception is added.
