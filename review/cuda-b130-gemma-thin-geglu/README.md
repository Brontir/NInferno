# Streaming separate BF16 GeGLU on thin planes

This packet measures the activation after a separate per-layer embedding (PLE) gate projection. Gemma 4 E2B and E4B use a 256-channel plane with a 35- or 42-plane multiplier stride. In `src/models/gemma4/target.cu` the multiplier is a layer slice of `ple_rows`. The short projection fusion declines calls above 64 tokens in `try_gemma4_ple_gate`. The fallback projects into a dense BF16 gate then calls the separate `gelu_tanh_mul` tested here.

`results.md` has all aggregates, including misses against the best existing implementation. `cells.csv` retains each comparison and `samples/` every raw time. These are isolated CUDA graph calls with generated values. They exclude the gate projection, the PLE output projection, other layers, and host launch overhead. The runs do not establish the address history or tokens/s of a live model.

## Recheck without a GPU

Run in this directory with Python 3.10 or later and the proposed checkout including git history.

```sh
sha256sum -c SHA256SUMS
python3 verify_source.py /path/to/checkout
python3 verify.py > replay.csv
cmp cells.csv replay.csv
python3 summary.py > replay.md
cmp results.md replay.md
python3 verify_tables.py
```

`verify_source.py` compares all four frozen kits against the checked-out CUDA code and the control at `0d77e540047a21c940d3b6f7c04d5eec3e916f86`. It checks the original wide early return before the new thin dispatch. Widths 512, 1024, 2048 and above still go directly through the old column launcher. All packed gate/up calls, thin calls up to 64 tokens, 4-byte-only alignment, non-dense gate planes, non-power-of-two widths and widths below 64 retain their previous routes. The proposed branch uses no additional workspace.

The timing kits issue the matching device launches directly. They do not invoke host tensor validation or model dispatch. Run the existing Gemma 4 fused operator test with the proposed additional public API cases on a linked build to test those boundaries.

## Recheck with CUDA

Example Linux commands follow. Each replay uses a fresh directory printed on stderr. `runs.json` provides all seeds, paired cycle counts and toolchains. Select the matching architecture for each device.

```sh
bash reproduce.sh sync 86 > screen.csv 2> screen.log
bash reproduce.sh hold 89 > staged.csv 2> staged.log
bash reproduce.sh rotate 120a pinned > full.csv 2> full.log
bash reproduce.sh mixed 89 > reused.csv 2> reused.log
bash reproduce.sh held 86 > holdout.csv 2> holdout.log
bash reproduce.sh chat 89 > prompt.csv 2> prompt.log
```

SM86 and SM89 used CUDA 12.8.93 with `-rdc=true`. SM120a used CUDA 13.4.59 with `-rdc=false`. The optional `pinned` argument for SM120a installs the compiler in that run directory using public Linux x86-64 wheels whose URLs, sizes and SHA-256 values are in `cuda134/pins.json`. Omit it for an existing toolchain. All use C++20, `-O3 -lineinfo -DNDEBUG`, no fast math. No external weights are required.

For an independent CPU-side build check, `windows.csv` records ELF device text SHA-256 comparisons on Windows. The 40 checks cover the three existing instantiations and the candidate in the full translation units versus the hold kit, plus each retained entry before versus after the patch. These are pre-link checks, including compile-only SM75. They do not assert Linux binary identity. Recreate with an initialized compiler environment, nvcc and cuobjdump on PATH.

```sh
# CUDA 12.8.93
python3 words.py /path/to/checkout 75 86 89 > check12.csv
# CUDA 13.4.59
python3 words.py /path/to/checkout 120a > check13.csv
```

## Controls, order and exactness

- `flat` is the shipped 256-thread two-BF16 stream. `x2` and `x4` force both existing 128-thread column kernels on the same inputs, including shapes the launcher would decline. The forced baseline takes the fastest of all three within each pair. A further control admits an experimental 64-thread version of `x4`. The last column also admits the experimental `mask4` stream with two strided inputs.
- `slices` processes four BF16 values per thread in a 128-thread CTA. Gate and output use the dense stream index. A mask and shift map only the multiplier to its token stride. The original FP32 GELU, multiply and BF16 round-to-nearest remain intact. There is no reduction. The last shape at T4097 exercises the grid-stride iteration beyond the 4096-CTA cap.
- Inputs are generated BF16 values in [-4, 4] in steps of 1/256. Untimed stress calls cover all 65,536 BF16 gate patterns, including signed zeros and NaNs, with finite multipliers. Before timing, compare complete outputs including both sentinels by bytes to `flat`. Stress cases also compare the source buffers before and after the launches and repeat the reference. Each kit carries its prediction and source hash manifest.
- Each cycle shuffles the kernel order then exactly reverses it. CUDA events time warmed graphs. Use the arithmetic mean within a forward/reverse pair for each arm. Per cell report the median paired ratio minus one in percent, with equal weight across cells for group medians. Times in microseconds are medians computed independently. Dividing two reported group times does not reconstruct the speedup.

## Experiments and exclusions

1. `test` is archived only. Its host-to-device upload ordering was not guaranteed before the non-blocking stream used the buffers. The first signed-zero mismatches were between existing `flat` and existing `x2`, before testing the candidate. Exclude every initial run, including the 3080 pass. The original cause was not traced in a profiler.
2. `sync` added a device barrier after upload, source checks and a repeated reference. This screen compares 2D tiling, packed widths and shift-based indexing. The four-value masked stream was the strongest of these at W256. All later comparisons retain the synchronization and guards.
3. `hold` uses a fresh seed and eight rotating gate/output addresses, with distinct multiplier slices for each padded plane. Calls per graph are 32 through T1024 and 16 above it. At W256 T4096, eight padded calls touch 48 MiB. Dense S1 uses one shared multiplier. Report W64 and W128 and dense inputs separately from the model shapes.
4. `rotate` visits all 35 or 42 slices in reverse order, each with a separate gate and output. A graph at W256 T4096 touches 210 or 252 MiB. `extra` uses the same rotate kit and seed in a separate run. Keep both sets separate. The long full-rotation differences versus the fastest forced kernel are small and sometimes negative.
5. `mixed` reuses gate and output addresses over all multiplier slices. Its untimed pass rewrites the gate between layers using distinct device-to-device copies and snapshots every output against the baseline. Its timed graph keeps the last gate values fixed and cycles through all multiplier slices at the reused addresses. This isolates address reuse without timing copies or simulating intervening work in a model.

6. The original packets were cut at a3dc9464647817642aaa8c9fd0b688feb845bf6d. The later shared scratch update in #2574 changed other kernels in the translation unit. At 0d77e5400 the production math, dispatch, GEGLU device source and pack layout are unchanged. Rebuilt the full device text check at that revision and used exactly the same mixed packet on additional GPUs, with a different seed and 11 paired cycles. The held table reports this second set separately.

7. A prompt retaining a single output narrows at its last owning attention layer (decision 277). Before the PLE part of that layer, **target.cu** narrows the residual and PLE columns. E2B shares the final 20 of its 35 layers, and E4B shares the last 18 of 42. The full-width GeGLU therefore sees slices 0 to 13 of 35 or 0 to 22 of 42. The chat packet tests that prefix in layer order with the same intermediate checks outside timing. The mixed and held packets visit all 35/42 slices, as many as a scoring call with no narrowing, in reverse order. No timing includes the short remainder after narrowing.
