## IQ2_S fragment Down at K512, eight slots

The 8-slot A16 Down gains **1.162×** across 208 direct cells, including fixed-hot weights. A separate 52 cells with a relocated pointer table gave **1.306×**. All 260 cells beat the #2459 baseline by at least 5%. The worst was 1.066×. These are isolated kernel results with real weights and synthetic activations and routing.

Qwen4 35B-A3B UD-IQ2_XS has 24/40 trunk Down tensors of this geometry and codec. UD-IQ2_XXS has 8/40. The converter defaults to fragment order. At four 128-value steps the narrow heuristic picks four row warps and one warp in K. This remains an A16 Down when GateUp uses R8 on native BF16 tensor hardware.

### Independent held-out tensor

Weights come from blk.28 of UD-IQ2_XXS after two screens on blk.12 of UD-IQ2_XS. The times below use the rotating 48-expert pool and show medians in microseconds. The two right columns give geometric means over 13 widths T1–64. Widths above the normal short round are stress tests on the same schedule.

| GPU | T3 before → after | T4 before → after | Direct | Relocated |
|---|---:|---:|---:|---:|
| RTX 3090 | 19.36 → 16.68 | 25.25 → 21.28 | 1.155× | 1.355× |
| RTX 4070 Ti | 20.99 → 18.64 | 26.85 → 24.06 | 1.136× | 1.287× |
| RTX 4090 | 10.41 → 9.17 | 13.43 → 11.78 | 1.122× | 1.293× |
| RTX 5080 | 15.35 → 12.15 | 19.50 → 15.24 | 1.238× | 1.289× |

### Scope and trade-offs

This stacks on #2459 at 8e1e526e1. Its existing byte-pair decoder is limited to split-K jobs. The four-row-warp path still uses Iq2Signs. This adds that missing route by pairing whole-block loads and reusing the short Down helper from #2445. The latter handles the separate IQ2_XS codec and shares the loop with IQ3. If #2445 lands first use the shared overlay in the evidence kit. It also factors out the scale and fit check. No table change, repacking, new format, extra scratch or change in FP32 reduction order.

The 1.10–1.25× direct forecast held. The extra compact-grid work failed to improve on B broadly. U was faster overall at 1.185× direct, with explicit register activation loads and paired high indices, but slower on RTX 5080. It would duplicate or specialize the shared loop for a 2.0% pooled gain. B reached 0.968× of a retrospective per-cell choice of the fastest experimental arm, with its largest gap at T2 fixed-hot on 4090. None of those alternatives is deployed on this path. All comparisons are retained.

### Verification

13 alternating ABBA/BAAB quartets per held-out cell, no exclusions. The four holdout runs made 6,440 full-output byte checks. Across the two screens and holdout there were 13,163. All passed. Additional checks include guard bytes, CPU scalar dots at six rows per output slot, every grid index and sign, 19 dispatch rejections per GPU, row padding, sparse IDs, bias, PDL on SM120a, and relocated device pointers. The timing builds use CUDA 12.8.93 on RTX 30/40 and 13.4.59 on RTX 5080.

CUDA 13.4.59 translation-unit checks retain all 83 prior bodies on SM86 and SM120a and all 81 on SM75. The two new bodies add 35,072 and 34,176 instruction bytes on SM86 and SM120a. Both match the timed source when compiled with the same toolchain. The patch also extends the FP64 and relocated-byte operator tests for CI. Full model throughput and PCIe transfers were not measured.

## Why this reaches short rounds

In pinned Qwen4 35B-A3B splits, 24/40 trunk Down tensors of UD-IQ2_XS and 8/40 of UD-IQ2_XXS use IQ2_S with K512 and 2048 output rows. These counts describe format eligibility. Conversion selects fragment order for IQ2_S under Auto (src/convert/expert_layout.cpp, frag_measured_faster). At four 128-value steps the heuristic narrow tile is schedule 3 (src/ops/moe/moe.cpp, down_schedule_of and plan_for, src/ops/moe/moe_plan.cpp, down_streaming_schedule). On native BF16 tensor hardware down_r8_rule leaves this Down on A16 even if GateUp uses R8. Grouped W4A8 does not accept IQ2_S fragment banks at this revision (src/core/ggml_frag.cpp). Route table overrides, wider tiles and published order are outside scope. T48/64 are schedule stress tests.

Decision 415 (#2459) pairs high-index bytes for a step tile with a single warp in the output dimension. Here there are four such warps and only one in K. The existing direct call still instantiates Iq2Signs. Decision 401 (#2445) addresses plain IQ2_XS and factors a device helper out of IQ3_S. Neither change on its own or applied together selects this kernel. Primary stacks on #2459. It includes the byte-identical moe_iq_short_down.cuh from #2445. If that header already exists, audit/patches.tgz contains shared.patch as an alternative for both branches rebased on #2442. This also factors the scale and fit check for the two codecs without importing unrelated kernels into the Frag translation unit. Use one patch only.

## Arms and predictions

Each archive includes its original forecast.md. First expected 1.10–1.25× over deployed A and tested extra changes to grid staging. Follow-up tried a further 2–7% from loads, bias and barrier overlap. Final B was frozen before changing to the second quant and layer.

- A uses the deployed w4×1 schedule. Direct calls reach iq2_down_moe_gemm_kernel with Iq2Signs. Moved calls reach the existing relocated_moe_gemm. O is the ordinary register MMA, P transfers only the paired index bytes, W transfers only the two-step helper and scale, B combines the two, F uses eight row warps instead of four.
- The first screen tries a compact grid with scalar S, 4-byte asynchronous C, aligned vector V, pre-expanded vector M, direct immutable D, 16-byte asynchronous X and 8-warp vector or async G/H. The aligned clone avoids assuming the original grid has 16-byte alignment.
- The second screen uses B with bias reuse L. J adds explicit unmasked activation reads, filling unused columns with the first live input. Q merges paired qh words, Y moves the first loads ahead of staging. U=J+Q, T=J+Y, R=Q+Y, Z=J+Q+Y, N uses eight warps for Z. The holdout carries both U and T. These cost an extra specialized loop and did not add at least 5% over B broadly. All controls remain visible.
- In the compatibility probes P and O both reach the same relocated control. The raw GPU checks include these aliases. Neither is counted as a separate optimization.

## Correctness and method

Each tensor consists of 256 complete experts, 85,983,232 source bytes, loaded with public ranges pinned by revision, offsets and SHA-256. The fixture converts the 72 code bytes into ggml_frag_v1 order per block, leaving 8 high-plane bytes and the 2-byte block scale. Token assignments and BF16 inputs are generated. No model weights are distributed.

First and next use layer 12, UD-IQ2_XS, seven alternating ABBA/BAAB quartets at T1,3,4,8,16,32 per arm and distribution. Hold uses layer 28, UD-IQ2_XXS, thirteen quartets at T1,2,3,4,5,6,8,12,16,24,32,48,64. CUDA events time graph replays after three warmups. Each graph rotates through as many disjoint subsets of the real bank as fit. The repeat pattern has identical eight logical experts per token but rotates the physical bank. Warm repeats the very same physical rows. Scatter samples 256 experts, skew48 samples 48 and moved adds a reverse pointer table to skew48. The table points to device memory only. Timing remaps active experts densely for rotation, while the separate correctness pass preserves sparse IDs. The 48-pool is a synthetic locality scenario. These runs do not replay a real router trace or a full model graph.

Each cell reports the median of (A1+A2)/(B1+B2) and the medians of both elapsed times in microseconds. The two statistics need not divide exactly. Summary ratios are equal-weight geometric means of cell medians. Direct includes warm, rotating excludes warm and moved. The fastest experimental control is chosen retrospectively per cell including stock, using ratios normalized to that arm's own A. The envelope combines separate paired timings. controls.csv also includes the narrower A/O/P/W/F envelope. No samples are removed. drift.csv reports order sensitivity and baseline spread.

The GPU checker compares whole output bytes and guard regions for every listed arm. The CPU reference checks six rows per output slot using quantized inputs, signed scalar grid values and FP32 accumulation, with 0.41% relative plus 2e−6 absolute tolerance for the BF16 result. The grid entries come from the production magnitude table. Compare_all checks all 1024 indices, 256 sign bytes, 8 index positions and 2 lane halves under two filler contexts, against the uncompressed grid. The holdout exercises 19 refused calls, layout padding of eight BF16 elements per input/output row, sparse IDs, direct and relocated banks, empty job slots, partially full jobs, bias on/off, and a delayed dependency on SM120a. PDL is enabled for correctness, disabled for isolated event timing. The operator tests added to the patch require regular project CI. They compare two-subtile launch bytes and an FP64 reference and exercise mixed host/device relocation.

## Reproduce

Run python3 verify.py from this directory. It validates manifests, archive digests, code identity, run return codes, widths, sample counts, correctness checks and every generated CSV. It uses no GPU, third-party library or network. To replay a GPU kit extract it into an empty directory on a machine with Nvcc and Python 3 and invoke run.sh. Network access is required only for the public tensor ranges.

~~~bash
for run in first next hold; do
  mkdir -p "$run"
  tar xzf "kits/$run.tgz" -C "$run"
done
# Target 86, 89 or 120a as appropriate
sm=86
(cd first && bash run.sh "$sm" 7 59611 >run.csv 2>test.log)
(cd next  && bash run.sh "$sm" 7 59653 >run.csv 2>test.log)
(cd hold  && bash run.sh "$sm" 13 59713 >run.csv 2>test.log)
~~~

The supplied RTX 30/40 runs use CUDA 12.8.93 with RDC, RTX 5080 uses CUDA 13.4.59 with whole-program compilation. The SM120a host base image's version.log shows 12.8.93. A pinned override reported in each corresponding test.log supplied the actual CUDA 13.4.59 toolchain. The target flags are included in build.sh. Hardware and toolchain differences preclude attributing cross-GPU differences solely to the architecture.

## Translation unit checks

B is timed through the production host guard extracted verbatim into candidate.cuh. The probe supplies build_features for the native target, the same schedule table from moe_plan.cpp and minimal link dependencies. Controls launch the kernels reached by the existing w4×1 route. The two screening archives use the #2445/#2459 fixed dependent schedule spelling to avoid a discarded zero-length array under MSVC. The final holdout builds the unmodified #2459 decoder header. Local SASS checks used CUDA 13.4.59 with MSVC on complete production translation units, before linking. They are distinct from the timed Linux builds.

On SM86 and SM120a all 83 previously emitted kernel bodies remain identical. Two new kernels add 35,072 and 34,176 instruction bytes, respectively. All five matching production and holdout specializations have identical instruction words. stack86*.csv separately compares primary to shared for Frag and the rebased #2445 to shared for IQ2_XS. Both comparisons preserve every one of 85 kernel bodies on SM86. The optional overlay archive includes the rebased IQ2_XS wrapper and common helper for reproducing these checks. Any source formatting in the pull request may change host-only line wrapping.

~~~bash
cd hold
src=src/ops/moe/moe_gemm_ggml_iq2s_frag.cu
for sm in 86 120a; do
  arch=${sm%a}
  flags=(-O3 -std=c++20 -DNDEBUG -arch=sm_"$sm" -DNINFERNO_BUILD_ARCH="$arch"
         -DNINFERNO_BUILD_ARCH_LABEL="\"$sm\"" -Iinclude -Isrc -Igenerated -c)
  if [[ $sm == 86 ]]; then
    flags+=(-rdc=true -DNINFERNO_WITHOUT_NVFP4)
  else
    flags+=(-rdc=false -lineinfo -DNINFERNO_BUILD_ARCH_SPECIFIC)
  fi
  nvcc "${flags[@]}" "before/$src" -o old.o
  nvcc "${flags[@]}" "$src" -o new.o
  nvcc "${flags[@]}" main.cu -o probe.o
  python3 ../audit/audit.py old.o new.o probe.o >"audit$arch.csv"
done
~~~
