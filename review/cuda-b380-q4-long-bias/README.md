## Scope

A later bias must replace an earlier entry for the same token. At aeca5ceaa the Program builds a full float table on the host. A pending implementation handles at most 256 entries by checking each adjustment against every later one. Neither provides a sparse route for longer lists.

First eliminate a leading run of duplicate tokens by retaining its last adjustment. The retained token undergoes the original range validation. A sole survivor can be passed by value. For larger sets, stage the entries once and reuse the output table as one-based integer indices. Atomic max chooses the last occurrence no matter which CTA runs first. After the grid boundary each token has one writer. It reads the winning float, preserving signed zero and bans without any arithmetic.

The long path takes 257 to floor(V/8) entries for domains V of at least 65536. This caps host transfer at one quarter of the dense table. It needs space for the entries in the existing scoped arena. Other conditions retain the current setup. The hook is shared by the Qwen runtime and checks no model or board names. When integrating alongside the short-list proposal, try the current short-list path when this function returns false.

## Results

The two timing columns are geometric means of the within-cell medians. Paired speedup takes the geometric mean of the per-cell median speedup. Strict uses the lower of that speedup and the ratio of the two medians in each cell. Win counts and floors use strict. Each cell has eleven randomized ABBA or BAAB pairs after warmup. Seeds 6791, 20087. NVIDIA RTX 5090 (170 SM, CUDA runtime 12.8), generated inputs, operation-level wall times in microseconds. The separate seed rows are repeated runs, not independent workload samples.

| Series | Before µs | After µs | Paired × | Strict × | ≥1.05× | Slower | Floor × |
|---|---:|---:|---:|---:|---:|---:|---:|
| All primary | 44.368 | 7.901 | 5.619 | 5.610 | 300/300 | 0 | 1.602 |
| Seed 6791 | 42.329 | 7.227 | 5.864 | 5.852 | 150/150 | 0 | 1.630 |
| Seed 20087 | 46.504 | 8.638 | 5.385 | 5.378 | 150/150 | 0 | 1.602 |
| V=248077 and 248320 | 52.607 | 8.309 | 6.335 | 6.326 | 260/260 | 0 | 2.240 |
| V=65536 control | 14.662 | 5.696 | 2.578 | 2.571 | 40/40 | 0 | 1.602 |
| N=257–1024 | 38.545 | 5.118 | 7.537 | 7.528 | 100/100 | 0 | 2.493 |
| N>1024 | 47.601 | 9.817 | 4.852 | 4.843 | 200/200 | 0 | 1.602 |
| parameter controls | 68.927 | 9.046 | 7.622 | 7.608 | 300/300 | 0 | 1.140 |
| prebuilt controls | 35.589 | 7.900 | 4.507 | 4.498 | 300/300 | 0 | 1.270 |
| outer controls | 54.427 | 9.723 | 5.612 | 5.593 | 40/40 | 0 | 2.354 |
| Forced 256, one ID ≤ 517 | 5.321 | 3.923 | 1.357 | 1.353 | 14/14 | 0 | 1.158 |
| Forced 256, partial run | 62.460 | 9.399 | 6.641 | 6.633 | 60/60 | 0 | 1.140 |
| Forced 256, other patterns | 103.241 | 10.559 | 9.778 | 9.762 | 180/180 | 0 | 1.610 |
| First screen, dense | 128.504 | 16.403 | 7.840 | 7.830 | 240/240 | 0 | 1.520 |
| First screen, forced 256 | 93.074 | 17.959 | 5.185 | 5.178 | 222/240 | 13 | 0.676 |
| First screen, prebuilt | 103.022 | 16.315 | 6.323 | 6.312 | 239/240 | 1 | 0.997 |
| Lower per-cell gain across algorithms | 28.797 | 8.455 | 3.408 | 3.400 | 300/300 | 0 | 1.140 |

The proposed path took 0.178 of the current time, inside the predicted 0.08–0.40 range. At 257–517 repeated entries the 1.353× gain over extended short lists was below the second forecast of 2×, though the confirmation had no slower cells. This is once-per-request bias setup. Host and PCIe costs are material and no model throughput gain is claimed.

## Validation and limits

Time the host build and pageable upload against validation, prefix elimination, transfer, lane clear and CUDA winner resolution. Workspace selection, allocation and downstream draws are excluded from both. Each sample has six calls, three for the extended parameter control. All target and neighbouring lane bytes are checked alongside the staging guards and surviving entries.

Domains are 248077 and 248320 around the Qwen4 head plus a smaller 65536 control. Lengths include both boundaries, 257, 391, 517, 991, 1653, 2399, 6171, 9137 and 15139. Five patterns cover random tokens, a repeated ID, clustered IDs, a mixture including first and last tokens, and a repeated prefix overwritten after other IDs. The last adjustment is negative zero in each case.

The parameter control repeatedly invokes the actual pending 256-entry kernel, preserving list order between calls. It clears the lane only once. The prebuilt control only uploads a ready-made dense host table. Outer controls compare against dense at 256 and above the upper limit, outside the proposed dispatch. The final row selects the lower strict gain from the dense and extended parameter comparisons independently per cell. Each pair remains intact.

The first screen used four patterns with no prefix elimination on other hosts, seeds 3919 and 92761. It had 13 losses versus the extended control. All were one repeated ID at 257–517 entries. It also lost one prebuilt comparison. Those source files and runs are included in first-screen. The final run adds the partial prefix case. Differences between hosts preclude attributing the change in overall speedup to prefix elimination alone.

The in-tree ninferno_long_bias_test checks range boundaries, a late rewrite, all duplicate entries, signed zero, adjacent lanes and a nonempty workspace.

The two long sampling setup drafts were checked together on the pending overlay above aeca5ceaa. GCC 15.2 syntax checks of the edited C++ files and CUDA 12.8 compilation of the touched CUDA sources for SM120a with MSVC passed. The cited measurements are the standalone runs. No full CTest or model-throughput result is claimed here.

## Reproduction

Run in the directory containing bench.cu on a machine with nvcc and a desktop RTX 5090. Each seed has its original CSV and diagnostics in the matching subdirectory.

~~~sh
PAIR_SEED=6791 bash run.sh 120a > 6791.csv
PAIR_SEED=20087 bash run.sh 120a > 20087.csv
~~~
