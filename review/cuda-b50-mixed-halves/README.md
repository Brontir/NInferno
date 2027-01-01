## Eight-slot exact A16 with mixed IQ2 Gate and Up

The two expert launches together run **1.468×** as fast as stock at 280cc6def on a held-out layer. **255/260** cells gained at least 10%, with a minimum ratio of 1.041×. The tests use real Qwen4 35B-A3B UD-IQ2_XXS weights with generated BF16 activations and top-8 assignments. The figures cover both projections and the intermediate rounding. They exclude the router, downstream layers, inference orchestration and PCIe transfers.

Decision 313 runs each bank separately. Decision 377 left this Stage::Half route on the generic kernel. The same warp split and the ordered epilogue now work for this route, retaining the rounded BF16 gate intermediate. IQ2_XXS Gate converts the positive grid and parity signs to byte selectors in shared memory. IQ2_XS Up reuses the established selector decoder. Each half can be accelerated independently, including mixed pairs with other codecs. The measured pair occurs in 24 of 40 trunk layers in the pinned checkpoint. This is the exact native BF16 route on eight slots, K2048, full row tiles. R8 and W4A8 keep their prior dispatch.

### Held-out layer 23

The time columns show medians in microseconds on the rotating 48-expert pool. The last columns average paired ratios geometrically over 13 widths T1–64. Direct includes scatter, skew, repeated and hot rows. Relocated adds device-side indirection. Wider T stress the same narrow schedule.

| GPU | T3 before → after | T4 before → after | Direct | Relocated |
|---|---:|---:|---:|---:|
| RTX 3070 | 110.97 → 70.78 | 142.43 → 87.65 | 1.548× | 1.506× |
| RTX 3090 | 52.26 → 34.56 | 67.47 → 42.60 | 1.484× | 1.474× |
| RTX 4090 | 29.48 → 19.24 | 36.15 → 22.89 | 1.373× | 1.457× |
| RTX 5080 | 35.94 → 23.73 | 44.66 → 28.97 | 1.456× | 1.513× |

Across GPUs, the rotating T3 and T4 cases average 1.502×. The same-address warm control gives 1.328× and relocated 1.487×. Each timing uses 13 alternating ABBA or BAAB quartets and retains every sample. Every GPU checks the gate bytes and final bytes against the prior GPU implementation and compares sampled reference dots on the CPU. The repository test adds mixed-bank checks with the real dispatcher and relocation path.

### Controls and limitations

- The layer-0 screen on RTX 3080, 3090, 4090 and 5080 gave 1.166× for the Gate-only tile, 1.144× for the Up-only tile, 1.367× for both, 1.074× for selectors alone, and 1.480× for both improvements. The initial 1.12–1.30× forecast was conservative. The held-out 1.30–1.55× forecast covered the aggregate.
- The uniform choice B is 0.995× relative to the per-cell fastest two-launch alternative on layer 23. Pairing both K steps for Up (E) gains 2.7% over B on the RTX 5080 and changes performance by -1.3% on the RTX 3090. The dispatch keeps the same loads across GPUs.
- A separate layer-0 experiment fused this specific codec pair and reused activations. It reached 1.772× vs 1.488× for B in the same experiment. That is the fastest tested direction for this particular pair. It requires a separate integration across the two bank dispatches and remains outside this patch.
- Local CUDA 13.4.59 SASS audits retained all existing entries byte-for-byte, adding four native entries and 49,152 instruction bytes on SM86, 61,952 on SM120a. The SM120a probe has six shifted constant-table addresses in the four IQ2_XXS bodies. All other words for the timed entries agree with the corresponding production translation units.

## Eligibility and prior decisions

At 280cc6def, decision 313 keeps two published expert banks in two formats. The first Stage::Half writes the activated gate in BF16. The second reads it, multiplies by the up term, and rounds again. Decision 377 moved GateUp, Up and Down to the ordered split-K step tile but left Stage::Half in moe_gemm_body.inc. The R8 pair-fold work and wide W4A8 releases use different activations, dispatch and kernels. This change retains the format boundary, BF16 intermediate, two launches, ordering, plan selection and estimator. No forced fast-mode changes.

The trace geometry is the mixed projection found in 24 of 40 trunk layers of Qwen4 35B-A3B UD-IQ2_XXS. For the grouped A16 path the invariant narrow plan uses schedule 0 at K2048, eight K warps, one 16-row tile, one 8-slot subtile. Gate and Up switch independently, keyed only by codec, role, native BF16 tensor support and geometry. Two complete 128-value steps per warp give K2048. Each term in a row's ordered sum remains attached to its original warp. Each launch hands pairs of active columns to the warps for the epilogue using the shared partial sums. The two codecs can still pair with other formats through decision 313. The held-out checkpoint pair is one example of that interface. The wide schedule, the other projection roles and the integer-activation paths remain on their prior routes. Forced widths 48 and 64 stress this specific schedule.

## Arms

- A is the currently reached generic schedule for both halves. G and U move only the Gate or only the Up to the ordered tile with their ordinary decoders. H moves both halves. R keeps the generic schedule with the selector changes. S puts just the existing IQ2_XS selectors on H. X puts just the new IQ2_XXS selectors on H. B uses both.
- D, E and P issue the loads for the two K steps together on the Gate, Up or both, respectively. E is the strongest broad paired alternative on SM120a in the first screen. D is retained in both layer-0 screens. The layer-23 holdout retains E and P.
- The separate together experiment tests a one-launch implementation with both decoding paths in the same CTA. F and M retain the two activation loads. V and N reuse 16 activation registers. M and N request the Up loads before the first gate math. They preserve the intermediate rounding. An extra instrumented specialization writes the rounded gate for the intermediate check, while the timed specialization writes the final result only. These controls are excluded from the shipping patch.

## Correctness and method

All three archives include their own frozen forecasts, source digests and manifest-verified byte ranges. Both layers use 256 complete experts, 69,206,016 source bytes for the IQ2_XXS Gate and 77,594,624 for IQ2_XS Up. The fixture splits each 66- or 74-byte block into code, scale and optional high planes without requantization. Public weights are fetched on demand. Routing and activation vectors are generated. No original tensor data is in the archives.

First and together use layer 0 with seven alternating ABBA/BAAB quartets at T1,3,4,8,16,32. Hold uses layer 23 with thirteen quartets at T1,2,3,4,5,6,8,12,16,24,32,48,64. CUDA events time graph replays after three warmups. Each graph rotates disjoint subsets of the real bank. Repeating the same eight logical experts per token still rotates physical banks. Warm repeats the very same physical rows. Scatter samples 256 experts, skew48 samples 48 and moved adds a reverse pointer table to skew48. The table points to device memory only. The timing remaps active experts densely for rotation, while the separate correctness pass preserves sparse IDs. These are synthetic locality scenarios. They do not replay a model or a real router trace.

Each cell reports the median of (A1+A2)/(B1+B2) and the medians of both elapsed times in microseconds per pair, including both launches. These statistics need not divide exactly. Summary ratios are equal-weight geometric means of cell medians. Direct includes warm, rotating excludes warm and moved. controls.csv reports the fastest experimental alternative chosen retrospectively per cell including stock, using ratios normalized to that arm's own A. The envelope combines separate paired timings. No samples are removed. drift.csv reports order sensitivity and baseline spread.

The GPU checker compares whole output bytes and guard regions. The CPU reference checks six rows per output slot using quantized inputs, signed scalar grid values and FP32 accumulation, with 0.41% relative plus 2e−6 absolute tolerance for BF16 and 0.9% across the two rounds. Compare_all checks all 256 indices, 128 masks, eight index positions and two lane halves against the generic decoder. The independent Python test computes every table result against ordinary BF16 bytes. The holdout exercises 38 refused calls, layout padding of eight BF16 elements per input/output row, sparse IDs, direct and relocated banks, empty job slots, partially full jobs, and a delayed dependency on SM120a. The low-level probe includes optional bias as an extra stress case. Ordinary mixed production calls are unbiased. PDL is enabled for correctness, disabled for isolated event timing.

## Reproduce

Run python3 verify.py from this directory. It validates manifests, archive digests, code identity, run return codes, widths, sample counts, correctness reports and generated CSVs. It uses no GPU, third-party library or network. A GPU replay requires a Linux host with Nvcc and Python 3 and network access to the public tensor ranges.

~~~bash
for run in first together hold; do
  mkdir -p "$run"
  tar xzf "kits/$run.tgz" -C "$run"
done
python3 audit/grid_test.py
# Target 86, 89 or 120a as appropriate
sm=86
(cd first && bash run.sh "$sm" 7 60131 >run.csv 2>test.log)
(cd together && bash run.sh "$sm" 7 60189 >run.csv 2>test.log)
(cd hold && bash run.sh "$sm" 13 60251 >run.csv 2>test.log)
~~~

The supplied RTX 30/40 runs use CUDA 12.8.93 with RDC, RTX 5080 uses CUDA 13.4.59 with whole-program compilation. The SM120a host base image's version.log shows 12.8.93. A pinned override reported in each corresponding test.log supplied the actual CUDA 13.4.59 toolchain. The target flags are included in build.sh. Hardware and toolchain differences preclude attributing cross-GPU differences solely to the architecture.

## Translation unit checks

B is timed through the production launch_step_half helper. The probe supplies build_features for the native target, the same schedule table from moe_plan.cpp and minimal link dependencies. A dispatches the same two generic specializations reached in production. Decoder XxsSigns is extracted verbatim from the new production file. The archives use the #2445/#2459 fixed dependent schedule spelling to avoid a discarded zero-length array under MSVC. It affects an unrelated one-warp-K fallback and is identical across both sides. Local SASS checks used CUDA 13.4.59 with MSVC on complete production translation units, before linking. They are distinct from the timed Linux builds.

The optional overlays in audit/patches.tgz include the original patch, a variant if #2445 is rebased first and the MSVC-only source workaround for trees missing #2445/#2459. Byte comparisons disregard random anonymous-namespace IDs in kernel names only. Compare old/new object files and a probe object, all built before device linking. For the exact baseline copy both the original entry and the original tile header to a separate include root as below.

~~~bash
cd hold
for sm in 86 120a; do
  arch=${sm%a}
  flags=(-O3 -std=c++20 -DNDEBUG -arch=sm_"$sm" -DNINFERNO_BUILD_ARCH="$arch"
         -DNINFERNO_BUILD_ARCH_LABEL="\"$sm\"" -Iinclude -Isrc -Igenerated -c)
  if [[ $sm == 86 ]]; then
    flags+=(-rdc=true -DNINFERNO_WITHOUT_NVFP4)
  else
    flags+=(-rdc=false -lineinfo -DNINFERNO_BUILD_ARCH_SPECIFIC)
  fi
  nvcc "${flags[@]}" main.cu -o probe.o
  mkdir -p prior/src/ops/moe
  cp before/src/ops/moe/moe_step_tile.cuh prior/src/ops/moe
  for codec in iq2xxs iq2xs; do
    src=src/ops/moe/moe_gemm_ggml_$codec.cu
    nvcc -Iprior/src "${flags[@]}" "before/$src" -o old.o
    nvcc "${flags[@]}" "$src" -o new.o
    python3 ../audit/audit.py old.o new.o probe.o >"audit$arch-$codec.csv"
  done
done
~~~

The SM86 hash checks cover 80 IQ2_XXS and 83 IQ2_XS existing entries. SM120a covers 80 and 81. Of the eight existing/new production entries reached by the benchmark per SM, SM86 reproduces all eight instruction streams byte-for-byte, SM120a reproduces the four IQ2_XS bodies byte-for-byte. The four IQ2_XXS bodies differ in the constant-table load address only. The six records in audit/offset.csv are all differing instruction words, including the two baseline bodies. Run python3 ../audit/offset.py new.o probe.o on the IQ2_XXS SM120a objects to print these differences.
