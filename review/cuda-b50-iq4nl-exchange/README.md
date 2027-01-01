## Read IQ4_NL expert blocks in pairs on the short unsplit Down schedule

A 64-row CTA at K704 reads 25,344 weight bytes. Each lane loads two adjacent code words in one 64-bit instruction, exchanges one word with its XOR-1 partner and consumes the original operands in order. All eleven pairs are issued before the unrolled decode. The BF16 codebook, activation loads, FP32 accumulation order, bias and output conversion stay the same.

This applies only to the 4×1 schedule on native BF16 builds in the existing kStepPairs range (80–88). Direct experts need 22 groups per row, eight-byte code alignment, four-byte scale alignment, whole 64-row CTAs, one subtile and unit row step. The previous #2442 split kernel remains in use for the invariant 1×4 schedule. No model or board names, runtime timing or selector changes. d95532225 and 77c8ee1c0 have the same relevant sources.

## Four Ampere devices, real Gemma 4 26B weights

A is the current speed path. W is the existing invariant split with a different floating-point reduction order. Q is the proposed register decode. The independent layer-22 bank in UD-IQ3_S was used to compare Q with the shared-table integration Z after the initial UD-IQ3_XXS layer-0 screens. Both checkpoints use IQ4_NL Down at 704×2816×128 in 30/30 and 29/30 layers respectively. Activations and top-eight assignments were generated. No model throughput or dispatch frequency is inferred.

Times use the fixture spread. Each aggregate takes the geometric mean of paired median ratios for T1–64. Rotating covers spread and uniform. All direct also includes repeat and warm. The cross-order column uses the smaller absolute production median per rotating cell. T3/T4 use three and four input tokens.

| GPU | T3 A → Q, µs | T4 A → Q, µs | T3/T4 W, µs | Rotating A/Q | Faster of A,W vs Q | All direct A/Q |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 90.91 → 65.16 | 122.68 → 89.08 | 76.07 / 109.36 | 1.412× | 1.217× | 1.413× |
| RTX 3070 | 57.54 → 50.53 | 77.41 → 68.98 | 53.37 / 74.44 | 1.125× | 1.095× | 1.209× |
| RTX 3080 | 38.76 → 32.11 | 54.07 → 43.81 | 35.04 / 48.13 | 1.233× | 1.129× | 1.263× |
| RTX 3090 | 43.08 → 30.94 | 55.40 → 40.24 | 33.94 / 52.63 | 1.375× | 1.207× | 1.342× |

- **1.281× over A on 104 rotating cases**, 1.279× at T3/T4. All 208 direct cases cleared 1.05× with a 1.096× floor.
- **1.161× over the faster production median** across rotating cases, 98/104 at least 1.05× and 4 slower. Worst cross-order result 0.894×. The alternative metric normalizing both arms to their paired A is 1.154×. These different-arm medians are sensitive to clock drift.
- The first integrated candidate Z used a 1 KiB table. Q measured 1.304× over A vs 1.206× for Z and 1.263× for unshuffled two-visit M. Against the fastest experimental control chosen separately per direct case, Q is 1.002×. There is no claim of a five-percent lead over every prototype.
- The earlier Q screen on the 4090 gave 0.944× vs A and the 5080 gave 1.169× vs A, 1.041× vs faster stock. Keep both out. SM80 and SM87 have not been measured. The four measured Ampere boards are SM86.

## New-seed rerun with the submitted Q launcher

| GPU | T3 A → Q, µs | T4 A → Q, µs | Rotating A/Q | Faster of A,W vs Q | All direct A/Q |
|---|---:|---:|---:|---:|---:|
| RTX 3060 | 90.26 → 65.09 | 126.87 → 90.40 | 1.407× | 1.220× | 1.412× |
| RTX 3070 | 58.79 → 50.88 | 79.76 → 69.31 | 1.157× | 1.115× | 1.230× |
| RTX 3090 | 39.79 → 28.53 | 48.44 → 39.73 | 1.197× | 1.039× | 1.213× |
| RTX 3090 repeat | 42.50 → 30.65 | 59.19 → 42.19 | 1.381× | 1.156× | 1.345× |

All release runs use the same layer and one new input and route seed. Q now takes the final host guard. After observing timing drift on the 3090 we ran the same kit again on another 3090 and a 3060. The table retains each run. Both 3090 measurements have equal weight in the pooled release ratios of 1.281× vs A and 1.131× vs the stronger old median. Across direct cases 203/208 cleared 1.05×, minimum 1.021×. The moved case intentionally falls back to A. The first 3090 release run is noisy. Its moved Q vs A control compares the same kernel and ranges from 0.922× to 1.071×. Across both confirmations, 14 direct Q cells had a greater than 5% gap between ABBA and BAAB median ratios, 14 on that run. Maximum gap 21.4%. The largest within-cell A max/min was 1.826. No outliers were removed.

## Validation

- 24,164 full-output byte comparisons with the matching W4×1 order, zero mismatches across all probes. W was checked separately against the CPU oracle. The oracle reads original GGUF bytes and samples rows of A and W. Coverage includes bias types, gapped IDs, guards, relocation, 31 rejected launches, all 65,536 selector quartets and every exchanged word in a CTA. The ungated screens also exercised PDL on SM120a.
- Local nvcc 13.4.59 on SM86 retained all 88 existing kernel instruction streams and added 34,432 bytes. Q uses 107 registers, no barrier and no spill. The new SASS matches Q in both confirmation probes byte for byte. SM89 and SM120a production builds exclude it. Timed runs on Ampere used CUDA 12.8.93. Machine-code identity refers to the separate local builds.
- MSVC syntax checking passed. The integrated engine test adds a CPU and forced generic fallback comparison plus relocation. This full linked test was not run here. Please verify it before merge.

# IQ4_NL Down at 704 inputs in Gemma 4 26B

The screens use layer zero of Unsloth Gemma 4 26B UD-IQ3_XXS GGUF at revision c099eb48e663fd284577b04978a94ffccb261841. Both confirmation suites use layer 22 from UD-IQ3_S at that revision. IQ4_NL Down tensors have dimensions 704×2816×128. Routing and BF16 input rows are simulated. The checkpoint tables have 29/30 and 30/30 IQ4_NL Down banks respectively. Actual usage depends on the active profile, weight layouts, and overrides applied by the planner. Timings cover one kernel, excluding downloads, preprocessing, plan selection and CPU launch overhead.

## Coverage and precision

The d95532225 narrow speed planner uses six 128-value steps for this shape. It chooses schedule 3 (W4×1) by down_schedule_of and down_streaming_schedule, except when the route table, tuner or another tier supersedes it. The invariant split is schedule 1 (W1×4) using the existing StepTile and its paired scale loader for aligned direct banks. Both controls and all experimental launches receive the same input bank and jobs. All relevant files are unchanged on 77c8ee1c0. Gemma 4 load_target.cpp selects generic_moe for the stacked GGUF banks. target.cu launches ops::moe with a separate router input on the expert branch stream, beside its dense GeGLU branch. A shorter Down projection may therefore overlap other work. The earlier c54c810d3 was folded into this split loader on perf/step-gate and in #2442. This candidate leaves that schedule unchanged.

For each of 64 rows a CTA consumes 22 blocks × 18 bytes, a total of 25,344 unique weight bytes per active CTA. Q fetches the 16 bytes of code per block in pairs of blocks. Four lanes now issue adjacent 64-bit loads and swap one word with their XOR-1 partner when consuming each pair. Relative to two disjoint 32-bit loads, this can cut sector requests at the load instruction from two to one per row and pair. L1 hits, DRAM traffic and scoreboard stalls were not profiled. A single warp still sees both m16n8k16 instructions per scale and the same 22 FP32 FMAs per output element in order. The selected CTA uses the existing codebook in registers. It reads no additional memory and allocates no workspace.

The full mask is safe because the early exits are CTA-uniform, the whole K pair and both weight rows exist, and missing columns use null activation pointers in generic::mma_step. Destination checks occur after all exchanges. A direct code base must be eight-byte aligned. Offsets from it are multiples of eight. Each scale pair starts on an even block, and requires four-byte alignment. The layout check also enforces 22 groups per row, unit row step, one subtile and whole CTA rows. Native BF16 and the existing paired-step architecture range are required at build time. The speed profile is unchanged. The guarded launcher leaves moved experts, other geometries and unsupported builds on their original path.

## Reproduction

Run `python3 verify.py` from this folder to rebuild each CSV in memory and compare it with the included files. No third-party Python packages, GPU or network are needed. The GPU sequence for each archive uses a fresh directory, a Linux CUDA development image and public HTTPS byte ranges. Retain the logs as shown below. The 30-series used 86, the 4090 used 89, the 5080 used 120a. CUDA 12.8.93 was used for 86/89. The 5080 test runner selected 13.4.59 after the container's initial compiler check. Its test.log shows the selected release.

```bash
mkdir first ring hold release
for k in first ring hold release
do
  tar -xzf "kits/$k.tgz" -C "$k"
done
python3 audit/proof.py first
(cd first   && bash run.sh 86 7 61037  > run.csv 2> test.log)
(cd ring    && bash run.sh 86 7 61057  > run.csv 2> test.log)
(cd hold    && bash run.sh 86 11 61081 > run.csv 2> test.log)
(cd release && bash run.sh 86 11 61129 > run.csv 2> test.log)
```

Only first and ring were timed on 89 and 120a. Use 86 for release. Its test directly calls the gated helper, so compiling that harness for 120a fails as expected. The production TU itself builds for 120a without the helper. The literal backslash-n immediately before the final Q paragraph in the frozen release forecast is a packaging typo. The original archive is retained exactly.

Every timed sample alternates ABBA and BAAB. One CUDA event pair encloses a captured graph of whole kernels per letter. Timings divide by graph-node count. Each graph rotates disjoint subsets of the real 128 experts. Timed runs map live experts densely and rotate those subsets while preserving the number of jobs and active slots. Uniform and spread shuffle live sets. Spread approximates counts from the repo fixture. Repeat sends all tokens to the same eight experts per node. The same small active set does not imply the same addresses across graph nodes. Warm uses the same eight experts and addresses. Moved uses a reversed expert pointer table and spread. The correctness suite uses gapped expert IDs, direct and relocated banks, no bias and FP32/BF16 bias, padded grid rows and optional PDL on 120a. Timed graphs use ordinary dependencies.

## Arms

- A is the original W4×1. The check compares all BF16 outputs against A except W, the existing W1×4 alternative which uses its own accumulation order. Both A and W are compared at sampled rows to scalar double dot products from the raw tensor on the first physical bank. W timing is an additional challenge to each speed claim.
- First explores a generic decoder with paired scales (P), with the table only (B), and with 64-value visits in each warp. L/M/N/R use register codebook decode with 1/2/4/11 outstanding visits. S/T/U/V/X use 1/2/3/4/11 and a 256-entry BF16 pair table. Y repeats T using two scalar scales. Direct banks use aligned scale pairs except Y. Moved banks use scalar scales for all new 64-value arms.
- Ring repeats M/R/T/U/X. C/D/E keep 2/3/4 visits in a preloaded ring without exchanging words. F/G/H add one XOR-1 exchange per 64-bit load, I/J/K also stage the nonlinear table. Q/Z are full unroll with that exchange without and with the table. The code address used for this exchange is aligned to eight bytes in the direct and moved fixtures. Every lane of the warp executes the exchange before any output tail check.
- Hold tests M/R/T/U/X/Q and the first integration of Z. On the moved case Z falls back to A, while Q uses the aligned fixture with scalar scales. The independent layer thus took part in the decision between Q and Z. Report direct and moved separately.
- Release tests the same arms with the proposed Q guard and fresh input and route seed. Q now falls back on moved calls. Both suites include 31 rejected launches in each check, with bad alignment, stage, plan, strides and layouts. This repeat is independent of the activation and job seed only. It uses the same held-out tensor as hold.

## Code generation

The complete IQ4_NL production TU and probe object were compiled on Windows with nvcc 13.4.59, separately from the Linux performance runs. GPU output equality is checked on each GPU. Object identity refers to the local objects only. File audit/patches.tgz contains qguard.patch (the sole proposed code and test delta), ready.patch and guarded.patch (the rejected shared-table path with and without the architecture gate). For source-only audits extract the matching archive in a clean directory, use its include, src and generated folders and compile the individual objects. Copy the file from before/src/ops/moe into a second tree for stock. Both Hold and Release embed the full tested IQ4_NL implementation including the launcher and the previous split decoder in candidate.cuh. The probe invokes only the specific original schedules and candidate, while the production TU instantiates all schedules.

- Windows SM86 used `nvcc -Xcompiler=/Zc:preprocessor -std=c++20 -O3 -DNDEBUG -arch=sm_86 -DNINFERNO_BUILD_ARCH=86 -DNINFERNO_BUILD_ARCH_LABEL=\"86\" -DNINFERNO_WITHOUT_NVFP4 -Iinclude -Isrc -Igenerated -rdc=true -c`. SM120a used the architecture-specific define, `-rdc=false -lineinfo`, with native NVFP4.
- `python audit/audit.py stock86.obj release86full.obj release86probe.obj` reproduces release86.csv. For q86.csv use auditq.py with the hold probe. Its explicit symbol mapping compares the direct Q arm with the final production symbol. SM86 retains all 88 older kernels byte for byte. All seven probe counterparts match their production instruction words. The additional kernel is 34,432 instruction bytes and uses 107 registers per thread, zero spills and no CTA barrier. Z used 128 registers and a 1 KiB table. audit/count.py accepts the probe object and the label Q (or Z) and emits static counts. Per lane Q has 22 SHFL.BFLY, 44 HMMA, 88 FFMA and 796 PRMT in the compiled path. Static counts do not measure throughput.
- obj86.csv, obj120.csv and stack86.csv audit Z and its gated equivalent. The 120a rehearsal of X's relocated form spilled 4 bytes stored and 8 loaded per thread. That branch is an experimental control only.
- MSVC syntax checking covered the added integrated test. Its direct call checks the unsplit plan against its own generic two-subtile fallback and the CPU reference. Its relocation call exercises fallback. The full linked engine test was not run here. Verify it in the target build before merging.

## Reading the results

The paired ratio is the median of (a1+a2)/(b1+b2). Each aggregate is the geometric mean of those medians with one vote per cell. In controls.csv, vs_faster_production divides by the larger of 1 and W's ratio. The suffix _us compares the measured median microseconds of both references with the experimental median. Results against the strongest experimental arm are separate. A favorable arithmetic order is never substituted for A during the byte test. The gap between ABBA and BAAB and the old sample's max/min are disclosed in drift.csv. Cross-order medians from different series have more exposure to host and clock variation. No samples were removed.
