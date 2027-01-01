Run python3 verify.py here to validate the archived data and reproduce cells.csv.
Extract replay.tgz and copy kits/ beside its contents for the original file layout. The following
instructions refer to the extracted files.

### Scope after decision 447

Since #2565, normal unbiased Q4_K Down in this prompt takes FP16 on SM86/89. The original RTX 30/40 timings describe the int8 kernel in isolation. **Count RTX 50 for the default fast route.** The direct aligned fragment Down still takes W4A8 there. No selector or precision change in this draft.

Same benchmark and patch, CUDA 13.4.59 sm120a. Across 76 real-weight cells on 4 boards, **1.0642× vs stock, 1.0574× vs the fastest stock control** including 16/32/64 slots. 53 reached 1.05× and 0 fell below parity against that control. At T4096 across all assignment patterns, the stronger comparison gives 1.0459× and 7/12 reached 1.05×. Times below are µs for uniform routing.

| GPU | T2048 stock → change | T4096 stock → change | vs stock | vs strongest | minimum | ≥1.05× |
|---|---:|---:|---:|---:|---:|---:|
| RTX 5060 Ti | 1050.8 → 966.5 | 1741.3 → 1639.6 | 1.0661 | 1.0575 | 1.0209 | 13/19 |
| RTX 5070 Ti | 1050.3 → 955.2 | 1742.0 → 1639.1 | 1.0707 | 1.0601 | 1.0173 | 14/19 |
| RTX 5080 | 463.0 → 425.8 | 767.4 → 724.0 | 1.0648 | 1.0601 | 1.0173 | 14/19 |
| RTX 5090 | 239.1 → 220.8 | 397.4 → 373.5 | 1.0551 | 1.0521 | 1.0129 | 12/19 |

All 1128 full-buffer comparisons matched. On 32 additional synthetic K/row cases 3 lost to an alternate width, minimum 0.9698×. Minimum vs the selected width was 1.0517×. One isolated Down projection with Qwen4 35B-A3B UD-IQ3_XXS block 16 weights and generated inputs. The whole model may require offload on a smaller device. No served throughput claim.

## Selection and evidence

This supplement reuses the RTX 5060 Ti and RTX 5080 runs from the original interleaved confirmation. Any additional rows are fresh runs. Do not double-count the two shared runs. The benchmark archive is identical, SHA256 be64c6d9b17936b08a3ec886a34a7f97d833b9e48ac2d0b1076bc85dc6afb8c5. Each GPU uses a 19-cell held-out real tensor set and 8 additional synthetic shapes, including all losses.

At c094eb9aff2de3e7031012a7b508e76a584fa8bc, src/ops/moe/moe.cpp fp16_bank checks native BF16, SM86 or SM89 and stage-specific constraints, including an unbiased bank, Q4_K in full 256-value blocks at K up to 4096 and no independently stored up half. The prefill_fp16_authority checks stages independently. It therefore takes this ordinary unbiased K512 stage on those two architectures. The same condition fails on SM120. Earlier T timings on other builds cannot be treated as evidence of default prompt exposure after that routing change. The new selector is outside this PR.

With default layout conversion, src/convert/expert_layout.cpp selects fragment order at every valid K for Q4_K. In src/convert/planner.cpp emit_halves skips a compatible GateUp group. The two IQ3_S banks per trunk block in this file have matching shapes and type, with no Down bias. The direct fast prompt on SM120 still uses W4A8 for these banks. With E256 top eight, a job width of 64 follows from over 32 average slots per expert at T > 1024. The launch requires the existing paired Down guard, aligned BF16 pairs, even output stride, complete rows and resident fragment-order Q4_K. Exact and offloaded calls are outside the claim. Fitting this one resident bank does not demonstrate that the complete model can run resident on the same board. The Qwen4 file has these Down tensors at trunk blocks 16 through 23. Gating and Up use IQ3_S there. The tensor table accompanies this replay.

The two production files, generic W4A8 body, test source and CUDA build flags for this kernel did not change in #2565. Of versioned files included by the timing kit, only moe_internal.h differs from c094eb9af after accounting for the proposed code. The kit is the original source, built against the pre-447 declarations. A second offline CUDA 13.4.59 sm120a audit rebuilt the replay with the updated header. All 17 W4A8 projection symbols had identical instruction words, including the shipped and proposed bodies. Reproduce in a fresh extracted directory using an x64 Visual Studio developer shell and sass/check.cmd. This header audit does not exercise a model or the host selector.

The real cells use CUDA event timings on one-node graphs. No GPU was filtered according to performance. The SM120a restriction here follows the changed model selector in decision 447. The setup quantizes generated activations in advance. Ratios are per-cell paired medians of nine ABBA or BAAB observations. Rotate arm order each round. The strict ratio is the minimum of the paired ratio and the fastest absolute stock median divided by the candidate median. Geometric means give all real cells equal weight. The table shows separate time medians. A and R are stock, L/M/H the corresponding independently regrouped widths, D the changed dispatch. P/F/U omit respectively the paired factor layout, joined fields and live bands. Allowing every unpublished ablation in the comparator gives 1.0059×, minimum 0.9680×, with 17/76 losses. These are engineering controls. No component is submitted separately.

Skew 0 draws eight distinct experts per token uniformly. Skew 1 makes half the draws from the first 64. Skew 2 uses round robin. Synthetic shape losses to alternate widths follow. RTX 5060 Ti K1536 T1280 0.9698× (width 32), RTX 5070 Ti K1536 T1280 0.9717× (width 32), RTX 5080 K1536 T1280 0.9832× (width 32).

## Reproduce

Run the following offline from the extracted packet.

~~~sh
sha256sum --quiet -c files.sha256
python3 verify.py > rebuilt.csv
cmp cells.csv rebuilt.csv
~~~

For a fresh GPU replay on one of the tested boards use Linux, CUDA 13.4.59, Bash, Python 3 and a compatible C++ compiler. The public range downloader requests only the 150,994,944-byte block 16 tensor and verifies its SHA256. A matching down.bin can also be prepositioned. Weights are omitted.

~~~sh
mkdir gpu
tar -xzf kits/balanced.tgz -C gpu
cd gpu
bash run.sh 120a 9 55859 > run.csv
~~~

The patch and test files are unchanged copies. No new code is required. Results for the other earlier experiments remain in the original review packet.
