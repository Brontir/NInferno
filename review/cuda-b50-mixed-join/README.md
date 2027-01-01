## One exact A16 projection for two mixed IQ banks

This extends #2471 at 2ed279ba6. A single CTA loads each activation packet once for both the gate and the IQ2_XS Up. It rounds the activated gate to BF16 in a register, then applies the Up term to that rounded value. Both sets of warp partials are added in the same order as the two launches.

The table reports isolated Gate and Up time with real Qwen4 35B-A3B weights and generated top-8 assignments and BF16 inputs. These are geometric means of paired speed ratios across T1–64 under the eight-slot schedule. Each row uses its confirmation bank. The split envelope includes the strongest two-launch alternative per cell measured against the common generic baseline.

| Gate paired with IQ2_XS | Cells | vs #2471 | vs 280cc6def | vs split envelope | ≥5% vs #2471 |
|---|---:|---:|---:|---:|---:|
| IQ2_XXS | 260 | 1.184× | 1.747× | 1.169× | 239/260 |
| IQ1_M | 195 | 1.580× | 1.815× | 1.286× | 195/195 |
| IQ1_S | 195 | 1.531× | 1.768× | 1.249× | 195/195 |

Across the 650 confirmation cells, 629 gained at least 5% over #2471 and 610 gained at least 10%. The code routes by quantization and geometry. No model or GPU lookup enters the decision.

### Microseconds for a short round

Each entry is #2471 → fused V for a rotating pool of 48 experts. The final column is the ratio over all widths and access patterns on that GPU.

| Gate | GPU | T3 | T4 | Geometric mean |
|---|---|---:|---:|---:|
| IQ2_XXS | RTX 3090 | 35.09 → 29.93 | 34.16 → 29.15 | 1.182× |
| IQ2_XXS | RTX 4070 Ti | 30.28 → 28.67 | 29.29 → 27.65 | 1.127× |
| IQ2_XXS | RTX 4090 | 19.53 → 17.37 | 19.37 → 16.64 | 1.234× |
| IQ2_XXS | RTX 5080 | 23.40 → 20.73 | 22.95 → 19.72 | 1.196× |
| IQ1_M | RTX 3090 | 45.61 → 29.10 | 61.10 → 38.12 | 1.596× |
| IQ1_M | RTX 4090 | 24.40 → 16.51 | 31.46 → 21.43 | 1.573× |
| IQ1_M | RTX 5080 | 30.99 → 20.76 | 42.79 → 28.24 | 1.569× |
| IQ1_S | RTX 3090 | 41.77 → 27.99 | 57.29 → 37.77 | 1.526× |
| IQ1_S | RTX 4090 | 23.03 → 16.51 | 29.41 → 21.22 | 1.493× |
| IQ1_S | RTX 5080 | 30.21 → 20.31 | 41.76 → 27.31 | 1.575× |

All three gates use the same template, with their existing signed grid decoders. At the pinned revision IQ2_XXS + IQ2_XS occurs in 24/40 trunk banks of UD-IQ2_XXS and 24/40 of UD-IQ1_M. IQ1_M + IQ2_XS occurs in 8/40 of UD-IQ1_M and 4/40 more of UD-IQ1_S. IQ1_S + IQ2_XS occurs in 16/40 of UD-IQ1_S. Both block-23 studies use the same Up tensor with different gates. Each IQ1 holdout is disjoint from its own screen. The three pairs together cover 24/40, 32/40 and 20/40 trunk banks in UD-IQ2_XXS, UD-IQ1_M and UD-IQ1_S respectively whenever this plan is selected. This affects the grouped native BF16 path with K2048, full 16-row tiles, eight K warps and a single 8-slot subtile. R8, W4A8, other codecs and other shapes retain their existing code.

### Controls and limitations

- The gate intermediate and merged outputs passed GPU byte checks. Across all screens, confirmation runs and the extra RTX 3090 repeat, the scripts report 54,024 output comparisons. The holdouts add 21 rejection cases, all four gated activation kinds, pointer-table relocation, padded rows, sparse IDs and delayed dependencies on SM120a. The CPU reference checks sampled scalar dots. Kernel times exclude PCIe, dispatch overhead and other layers.
- The RTX 4070 Ti IQ2_XXS result is 1.127×. At T16 with scattered experts the gain is indistinguishable from noise (1.00006×). In two cells a split alternative edges out V by under 0.2%. The primary RTX 3090 IQ2_XXS run used CUDA 13.4.59. The independent CUDA 12.8.93 repeat gives 1.213× and is excluded from the pooled means.
- The four-board IQ1_M and IQ1_S screens gave 1.569× and 1.473× against #2471. The confirmation runs change both the seed and the tensors relative to those screens. The IQ2_XXS confirmation revisits block 23 of the earlier split tests and has a fresh seed.
- Issuing both weight loads ahead of the first MMA (N) is competitive. Against the full retrospective set of control arms, V gives 1.009× / 0.998× / 0.994× in the table's order. No per-board routing is proposed. All control arms and raw samples are retained.
- Relative to the existing IQ2_XXS translation unit, local CUDA 13.4.59 builds retain all 82 prior instruction streams and add six entries, 135,680 instruction bytes on SM86 and 156,032 on SM120a. Both complete IQ1 confirmation probes reproduce the six production bodies byte-for-byte. The earlier IQ2-only probe on SM120a differs in constant table offsets. The estimator still counts two transfers for a fused layer. A separate price-only patch in the evidence offers a host-side adjustment for review.

## Reached code and measurement boundary

The validated two-bank case in src/ops/moe/moe.cpp has equal bank shapes, concatenated layout, no expert bias, gated activation, and a consistent direct or relocated pair. In the grouped A16 branch the first half can now consume both banks. A true launch result exits only the Gate/Up loop. Down and the rest of the operation still run. The guard keeps the existing path on an unsupported codec, a different tier, a different K or row geometry, a wider plan, an incompatible relocation pair and non-native BF16 hardware. The test in tests/ops/test_moe.cpp forces a second subtile for the two-launch reference. It keeps the K reduction unchanged. The IQ1 fixtures still exercise the K1024 fallback and extend coverage to K2048.

The public scripts read both full tensors with revision and digest checks. No weights are included. Every tensor has 256 experts, 512 rows, K2048. For one layer each, the IQ2_XXS, IQ1_M and IQ1_S gates occupy 69,206,016, 58,720,256 and 52,428,800 bytes. Each IQ2_XS Up occupies 77,594,624 bytes. Input planes are split without requantization. IQ1_M stores the binary16 scale across four high nibbles. The fixture checks its scalar reconstruction. The data sources in the public Qwen4 35B-A3B repository are pinned at e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda.

| Directory | Gate | Checkpoint | Block | Scope |
|---|---|---|---:|---|
| fuse | IQ2_XXS | UD-IQ2_XXS | 23 | Independent of the layer-0 fusion screen in #2471. Used earlier to verify the split implementation. |
| iqm | IQ1_M | UD-IQ1_M | 0 | Screening |
| iqs | IQ1_S | UD-IQ1_S | 8 | Screening |
| iqmh | IQ1_M | UD-IQ1_S | 24 | Held-out bank and different quantization recipe |
| iqsh | IQ1_S | UD-IQ1_S | 23 | Held-out bank |

Timed work is the combined gate/Up projection, gather and activation. It includes the two launches for the reference and the single launch for V. Shapes and planes follow production. It excludes host planning, weight conversion, PCIe, other kernels and timing of the C++ dispatch. Device-side graph replays avoid CPU stalls between the two launches. The bench builds the same GemmArgs and schedule, calls the CUDA helper directly and supplies the build capabilities. Only the repository tests go through the full operator. These replays cannot measure whole-model throughput.

audit/layers.csv enumerates all 120 trunk-layer pairs and byte offsets. To repeat this independently, run python3 audit/headers.py and compare its output with audit/layers.csv. It reads only three pinned public headers, about 33 MB total. A directory argument instead uses cached header0.bin in one subdirectory per quantization, as in the local check. The two block-23 studies use different gates. Their IQ2_XS Ups have the same digest, a28ad4d5268e. The IQ1 holdouts are disjoint from their respective layer-0 and layer-8 screens.

## Controls

A is the generic two-half schedule from 280cc6def. B is #2471. On IQ2_XXS it runs the two ordered signed half tiles. On IQ1 it already runs the signed IQ2_XS Up tile, while the Gate uses its generic kernel. E additionally pairs the Up loads in the IQ2_XXS run. H in IQ1 moves the Gate to the ordered tile without changing its decoder. D also adopts the existing Iq1Gate decoder. Each arm uses the original K order.

F fuses the two projections with separate activation loads. V reuses the register packet across projections and issues Up after Gate. N also requests the Up operands earlier. O in IQ1 uses the original Gate decoder in V. All candidates round the intermediate to BF16. Each arm is measured against A. V and additional challengers are also measured in a fresh paired comparison against B. controls.csv reports normalized times relative to the fastest alternative hindsight can choose per cell. The A rows include the largest control set, the B rows use only arms in that paired rerun. Treat ratios to this envelope as descriptive. It combines separately sampled timings.

## Correctness, cases and estimator scope

Each test checks the final projection from the shipping specialization byte for byte against A, including padding checks and guards. An instrumented copy of each fused arm exposes the intermediate BF16 gate bytes for a separate comparison. verify.py checks the V audit body against the timed kernel's source with only the symbol and final write changed. The scalar CPU reference decodes the GGML grids, signs and scales and checks six rows per active slot. Its absolute tolerance is 2e−6, plus 0.41% relative for the first BF16 conversion and 0.9% across both. The GPU equality check has zero tolerance. Each of the 16 correctness patterns per width combines sparse IDs or repetition, direct or relocated planes, row padding, SwiGLU, GeGLU, clipped or Situ activation. The low-level probe includes optional bias beyond the production contract. A delayed producer checks dependent launches on SM120a. Isolated event times disable PDL. The two sides of the comparison have identical options.

Timing uses three warmups before alternating ABBA and BAAB quartets. The CSV times are event microseconds divided by graph nodes in bank rotations, counting one pair as a unit. The reference graph uses two launches per unit. The graph rotates through disjoint groups of the 256 experts, preserving the job length histogram. Synthetic top-8 assignments choose from 256 or 48 experts (scatter and skew48), or repeat the same eight per token with fresh physical addresses (repeat). Warm reuses the same physical rows. Moved uses skew48 with a reverse table of device pointers. Correctness retains sparse IDs. Real offloaded pages are outside this timing study.

Each cell takes the median of (A1 + A2)/(B1 + B2). The elapsed-time columns take separate medians, so their quotient need not equal the paired median. Summary cells have equal weights in geometric means. T3-T4 uses scatter, skew48 and repeat. Direct includes those and warm. No samples are removed. A second independent RTX 3090 run of fuse is labeled repeat and kept separate from pooled means to avoid double-weighting one GPU. drift.csv gives both timing orders and baseline range.

The production patch leaves the ranking and layer estimator intact. The optional price-only.patch in audit/patches.tgz explores how to count one x transfer and one BF16 output while retaining both matrices in moe_layer_price. It targets the selected layer plan. It does not change the separate candidate ranking. Its host tests and the operator test were syntax-checked locally, with execution left to the build that links the complete GPU engine. The estimate in the unmodified cost model still uses two transfers for this case.

## Reproduce

Run python3 verify.py from the evidence directory. It requires Python 3.9+ only, checks the embedded probe contents and regenerates the CSVs in memory. GPU replay requires Linux, CUDA with nvcc and public tensor-range access. In each kit the build flags are in build.sh, the predicted gain in forecast.md and further source checksums in production.sha256 and files.sha256.

~~~bash
sm=86  # also 89 or 120a
for run in fuse iqm iqs iqmh iqsh; do
  mkdir -p "$run"
  tar xzf "kits/$run.tgz" -C "$run"
  case "$run" in
    fuse) samples=13; seed=60319 ;;
    iqm|iqs) samples=7; seed=60361 ;;
    iqmh|iqsh) samples=13; seed=60413 ;;
  esac
  (cd "$run" && bash run.sh "$sm" "$samples" "$seed" >run.csv 2>test.log)
done
~~~

The RTX 30/40 runs use RDC and the base CUDA 12.8.93 compiler except the first RTX 3090 fuse run, which uses CUDA 13.4.59. The RTX 3090 fuse repeat uses CUDA 12.8.93. All SM120a runs use a pinned CUDA 13.4.59 override with whole-program compilation. The base image version is 12.8.93 in version.log. Overrides are visible in the corresponding test.log. Neither board differences nor differences between the RTX 3090 runs can be attributed solely to the compiler. compiler.csv reports the actual compiler, RDC flag and ptxas register range for all mixed_step_kernel variants in each probe. They have zero reported spill bytes. The device frequency in each log is a snapshot and the clock can change during timing. The GPU probe includes the same dependent default-schedule spelling as #2445/#2459 for local MSVC compatibility, on both sides of each test. It affects an unrelated one-warp-K fallback.

## Production code audit

audit/held86.csv and audit/held120.csv retain all 82 prior IQ2_XXS translation-unit symbols and raw SASS instruction digests. Both complete IQ1 held-out probes match all six additional production kernels byte-for-byte, direct and relocated. The earlier, single-pair IQ2_XXS probe also matches both of its entries on SM86. Its SM120a version references the grid at a different constant-table address. The normalized hash masks just that literal on LDC.64 and LDCU.64 instructions referring to constant bank 4, with all other bits retained. The IQ1 exploratory binaries on SM120a also swapped the two shared-memory table offsets. audit/offm.csv and audit/offs.csv list all of those instruction differences. The held-out builds use the combined dispatcher and remove those differences.

The production comparisons use MSVC and CUDA 13.4.59 before device linking. They are separate from the timed Linux builds. The standalone harness in iqmh and iqsh embeds the complete production launcher and three format cases, copied from the .cu in the archive. The original fuse study has the same kernel and IQ2_XXS case in a single-codec host wrapper. The launch wrappers forward the Up planes and table while inheriting the common arguments from Gate. To repeat the object comparison with the local compiler, start in the evidence directory after extracting the five kits. Absolute hashes can vary by compiler and platform.

~~~bash
for sm in 86 120a; do
  arch=${sm%a}
  flags=(-O3 -std=c++20 -DNDEBUG -arch=sm_"$sm" -DNINFERNO_BUILD_ARCH="$arch"
         -DNINFERNO_BUILD_ARCH_LABEL="\"$sm\"" -Iinclude -Isrc -Igenerated -c)
  if [[ $sm == 86 ]]; then
    flags+=(-rdc=true -DNINFERNO_WITHOUT_NVFP4)
  else
    flags+=(-rdc=false -lineinfo -DNINFERNO_BUILD_ARCH_SPECIFIC)
  fi
  src=src/ops/moe/moe_gemm_ggml_iq2xxs.cu
  (cd fuse && nvcc -Istock/src "${flags[@]}" "stock/$src" -o ../old.o)
  (cd iqmh && nvcc "${flags[@]}" "$src" -o ../merged.o)
  for run in fuse iqmh iqsh; do
    (cd "$run" && nvcc "${flags[@]}" main.cu -o "../$run.o")
  done
  python3 audit/proof.py old.o merged.o fuse.o iqmh.o iqsh.o >"held$arch.csv"
done
~~~
