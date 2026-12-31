# IQ2_S BF16 expert tiles

This review covers one code change. It pairs the high and low bytes of two IQ2_S lookup indices with a fixed byte permute, then shifts the sign word once per four groups. The sign multiply emits the high-byte sign selectors in positions 5, 13, 21 and 29. The grid, shared table, scale formula, K ordering, MMA operations and output conversions are unchanged. No model or board names are part of dispatch.

## What ran

The initial baseline was e114bd56f (#2442). The main comparison and the independent Gemma repeat use abe9a94c9. The intervening Volta BF16 constants are outside these kernels. No MoE implementation changed in e7ff9926d. Each kit contains SHA-256 digests of the production files and a forecast written before its measurements. The original prediction lives in the kit. The repository entry is a retrospective transcription.

“Current” or A refers to the IQ2_S expert step tile from #2442. H is the paired-index and shifted-sign change. It runs only in the existing BF16 step tile for IQ2_S published or fragment mode. An eight-warp GateUp CTA must have whole K rounds, K divisible by 8 × 128. Other GateUp shapes keep A. The one-projection Up and Down step tiles keep their original eligibility and use H. The older one-warp-K Down fallback, IQ2_XS, Turing and Volta keep their existing decoder. R8, W4A8 and the general grouped fallback use separate decoders. No admission, format, expert allocation, generated route or pricing table changes.

All timings are device kernel times from CUDA Graph replay. These are isolated projection launches with public checkpoint tensors, generated activations and constructed top-8 assignments. They cannot establish a full-chat speedup, route frequency or native end-to-end inference correctness. The modes below are independent load patterns, without production traffic weights.

| Bank | Public checkpoint | Projection | Input × output | Experts |
|---|---|---|---|---:|
| q4 | Qwen4 35B-A3B UD-IQ2_XS | block 24 gate and up, IQ2_S | 2048 × 512 | 256 |
| q3 | Qwen3.6 35B-A3B MTP UD-IQ3_XXS | block 16 gate and up, IQ2_S | 2048 × 512 | 256 |
| g4 | Gemma 4 26B-A4B-it UD-IQ3_XXS | block 13 concatenated gate/up, IQ2_S, split per expert | 2816 × 704 | 128 |
| down | Qwen4 35B-A3B UD-IQ2_XS | block 12 Down, IQ2_S | 512 × 2048 | 256 |
| xs | Qwen4 35B-A3B UD-IQ2_XS | block 0 gate and up, IQ2_XS, pilot control | 2048 × 512 | 256 |

The Up-only test uses the gate rows of the q4 bank with Relu² as a synthetic stand-in. Down W4 at K512 is the normal short geometry. W8 is a stress case at that K with four idle warps. The two input formats are 2 = published and 3 = fragment. Stages are 0 = GateUp, 1 = Up, 2 = Down W4, 3 = Down W8. The broad launch sweep forces the production device kernel at the requested geometry. It bypasses the planner, so a particular deployed profile can choose a different implementation.

Scatter draws a different top 8 per token from the bank. Skew draws from 48 experts. Repeat chooses only eight distinct experts per round. Each graph rotates over disjoint dense physical bank ranges where possible. Exact gapped-assignment checks retain original expert IDs. Kernels use production max_jobs, so surplus job CTAs reject their work. Alternating ABBA and BAAB event samples yield one ratio per quartet, (A₁ + A₂)/(H₁ + H₂). A cell is the median of those ratios. The absolute microseconds in cells.csv are separate medians of both sides. A group is the unweighted geometric mean of its cell ratios. There is no outlier filtering. Timing excludes fetch, conversion, upload, graph construction, CPU references and any planner overhead.

## Holdout and decision

The original holdout tests H everywhere, before the final structural restriction. The first six columns in the table below summarize the 122 cells per board still eligible after that restriction. The final columns give a representative q4 fragment GateUp T4 scatter in microseconds.

| GPU | Geomean | Faster | At least 5% | Min | Max | Before | After |
|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 3070 | 1.09594 | 122 | 107 | 1.02877 | 1.14479 | 106.560 | 94.520 |
| RTX 3090 | 1.08548 | 122 | 101 | 1.02070 | 1.13659 | 51.648 | 46.016 |
| RTX 4070 Ti | 1.05570 | 122 | 78 | 1.00811 | 1.10860 | 51.584 | 48.640 |
| RTX 4090 | 1.04521 | 121 | 52 | 0.99471 | 1.13966 | 28.416 | 27.328 |
| RTX 5080 | 1.05092 | 122 | 49 | 1.01387 | 1.11989 | 31.114 | 29.982 |

Across 610 eligible cells, H/A is 1.06646×. 609 are faster, 387 clear 1.05×. One q3 published T1 on 4090 regresses to 0.99471×. Fragment scatter at T3 and T4 across q4 and q3 is 1.06951×, 20/20 faster, 12/20 above threshold. GateUp as a whole is 1.07022×, Up 1.06527×, Down W4 1.06686×, Down W8 1.04602×. The W8 stress case stays under 5% overall. The 4090 overall stays under 5%. The holdout forecast 1.04–1.11× for q4 was aggregate. Per-cell measurements include smaller gains and gains above 1.11×. No hardware counters were gathered, so instruction savings alone do not explain all residual variation.

The full unfiltered H/A holdout is 1.06688×, 802/810 faster, 522/810 at least 1.05×. It included 200 Gemma4 cells. Six RTX 5080 repeat cells at T8, 16, 24, 32, 48, 64 lost every quartet, with ratios 0.98228–0.98929×. A fresh seed in edge replicated those losses on 5080 and 5090 at 0.98670× and 0.98961× geometric means over these widths. The sign-only arm C remained slightly positive but averaged just 1.036× and 1.022× across all edge cases. Reverting incomplete-round GateUp to A gives up other measured gains there. The rule is deliberately conservative, based on a single incomplete-round geometry. It cannot prove the same behavior on every other K. Cells marked active in summary.csv are the eligible subset of the original holdout. The fallback itself was checked by code identity. There was no remeasurement of the complete post-guard serving engine.

## Earlier experiments and controls

- scale tested literal B, mantissa M, FMA F, scale lookup L, compact table C and compact plus mantissa X. None of its 648 cells reached 1.05×. The arithmetic controls checked every finite half scale and all 16 nibbles.
- quad tested cooperative scale broadcast Q and a warp factor LUT V. On IQ2_S, S broadcasts signs, C shifts the whole sign word and folds the selector shift, W combines Q and S, D combines Q and C. Only C was consistently useful across devices.
- layout tested a different, reversible arrangement of the same bytes. V rearranges codes, M transposes metadata, B combines them. IQ2_S B averaged only 1.02785× with common scatter losses. IQ2_XS B averaged 1.06631× and V 1.05252×. Rolling out B would require tracking resident storage, every alias, relocation and the other launch families. It is an independent feasibility result, excluded from the patch. In-place GPU conversion and round-trip timings appear separately in the logs.
- perm tested C sign-only, P paired indices alone, H both, G C plus a scale lookup, L H plus that lookup. edge reused these arms on the rejected geometry. H versus the fastest A/C/P/G/L per cell in the q4 pilot is 1.00535×, 0.99230× and 1.00589× on 3090, 4090 and 5080 respectively. These alternatives were experimental parts of one optimization. There is no additional 5% gain over all of them. controls.csv uses each arm's separately paired ratio against A, so the control maximum is an optimistic envelope of separately sampled candidates.

## Reproduce

Use Python 3.10 or later. Run `python3 verify.py` to verify all archived raw observations, kit hashes and table recomputation. Use `python3 audit/index_test.py` for an independent host check of selector bytes and `python3 audit/layout_test.py` for the rejected layout permutations. Samples, per-kit logs and compiler versions are under raw. Every observation has a successful process status. Startup attempts that never ran the CUDA kit have no timing rows.

For a new CUDA run, extract each kit into its own empty directory. Example for the five-board holdout on Ada with CUDA 12.8.93, Bash, sha256sum, Python and access to the pinned public GGUF ranges.

```
mkdir hold
tar -xzf kits/hold.tgz -C hold
cd hold
bash run.sh 89 13 59283 >run.csv 2>test.log
```

Use 86 on Ampere and 120a on Blackwell. Use native targets only. Each fetcher verifies exact byte ranges and hashes. The hold kit downloads about 592 MB total. The optional fourth run.sh argument is a quoted subset of q4, q3, g4 and down. The observations in this archive use all four. Matching the recorded hardware and software does not guarantee identical timings.

| Kit | Samples | Seed |
|---|---:|---:|
| scale | 7 | 59237 |
| quad | 7 | 59249 |
| layout | 7 | 59267 |
| perm | 7 | 59271 |
| hold | 13 | 59283 |
| edge | 13 | 59297 |

## Functional coverage and compiled code

Each hold job checks all BF16 outputs against A, two output red zones, gap-filled assignments, reversed expert placement, bias, strides and sampled CPU projections. In checked launches on SM120 the plan producer triggers the dependent launch before completing the count. The activation inputs are exactly representable BF16 values. CPU checks reproduce the subgroup dot ordering and compare the final sampled rows with BF16 tolerance. The bytewise full-output test is independent of that tolerance. Each selector sweep checks 1024 indices × 256 sign bytes × eight positions × two lane sides × two high-bit offsets. All 12 sweeps and 672 full direct/relocated checked cases per board passed. No claim is made for end-to-end logits.

The measured binaries instantiate production launch_step_tile_at and copy the decoder prefix before the older fallback body. The measurement harness directly selects the A or H type. In particular, the host typedef at the end of the prototype header in the hold archive is outside this extracted prefix. The final patch instead uses NINFERNO_BUILD_ARCH consistently in both host and device passes, retains the old GateUp symbol for partial rounds and makes the unrelated fallback schedule type dependent. Stock NVCC 13.4 under MSVC diagnoses a zero-length temporary in that discarded WK=1 branch. Both audit inputs apply the same dependent default type. No measured GPU test used MSVC.

Full CUDA translation-unit inspection uses local NVCC 13.4 with MSVC on sm_89 RDC and sm_120a whole-program. The two old and two candidate IQ2_S units per architecture contain 49 and 51 grouped kernel bodies per unit. Two extra bodies preserve incomplete-round GateUp. For each of the four builds the audit compares eight A and eight H bodies with the paired standalone object and checks the two retained fallback bodies against A. All other 41 kernels in each unit are unchanged. Static grouped-kernel code grows by 30,464 bytes in each sm_89 unit, and by 40,192 and 41,728 bytes respectively for sm_120a fragment and published. Combined growth is 60,928 and 81,920 instruction bytes per architecture. These are local compiler equality checks. Timings came from Linux NVCC 12.8.93. Run `python audit/audit.py /path/to/clean/abe9a94c9 89` or replace 89 by 120a. Static decoder guards were compiled for targets 75, 86, 89 and 120a. Tests added to test_moe.cpp exercise whole and incomplete K rounds against the two-subtile A16 path and the existing FP64 oracle. The standalone kits do not run the full repository test runner.

Run `python -B verify.py > rebuilt.csv` to validate all tables and emit the reconstructed cell list.
