## Scope

A GDN interior checkpoint currently starts a dependency chain of convolution launches per prompt and layer. The pending independent short-row kernel cannot consume a row whose history is written by a preceding piece. But this three-column history records the raw QKV inputs, independent of the output and of earlier snapshots.

Give each eight-column tile the three left neighbours from the original QKV input. Tile zero alone reads mutable history. It publishes every snapshot directly from the initial triple and raw columns. It walks the stops backwards and reads all three source values before writing a triple, allowing the first output state to alias the original state. Later tiles read only immutable raw QKV and weights. Four-tap order, FP32 SiLU, BF16 conversion and the dependent-launch signal are unchanged.

Use only when a real state cut is present in Qwen4 prefill, with 4–8 clients, 1–3 pieces per client and 1–32 columns per piece. The operator validates BF16 inputs, 2048 / 2048 / 4096 split, bounds and snapshot overlaps. Merge neighbouring execution-only segments that finish in the same state just as the caller already does. Every other case retains per-piece execution.

When integrating alongside the independent short-row PR, try the capture path and the independent-row path before the original fallback. The attached after-qconv patch targets that combined layout. Neither route accepts the other route's workload.

## Results

The two timing columns are geometric means of the within-cell medians. Paired speedup takes the geometric mean of the per-cell median speedup. Strict uses the lower of that speedup and the ratio of the two medians in each cell. Win counts and floors use strict. Each cell has eleven randomized ABBA or BAAB pairs after warmup. Seeds 37011, 41421. NVIDIA RTX 5090 (170 SM, CUDA runtime 12.8), generated inputs, operation-level wall times in microseconds. The separate seed rows are repeated runs, not independent workload samples.

| Series | Before µs | After µs | Paired × | Strict × | ≥1.05× | Slower | Floor × |
|---|---:|---:|---:|---:|---:|---:|---:|
| All primary | 29.038 | 3.776 | 7.692 | 7.686 | 216/216 | 0 | 3.882 |
| Seed 37011 | 35.954 | 4.050 | 8.880 | 8.872 | 108/108 | 0 | 4.508 |
| Seed 41421 | 23.453 | 3.521 | 6.663 | 6.658 | 108/108 | 0 | 3.882 |
| Four clients | 20.460 | 3.507 | 5.835 | 5.831 | 72/72 | 0 | 3.882 |
| Eight clients | 39.223 | 4.059 | 9.667 | 9.658 | 72/72 | 0 | 4.828 |
| Up to 8 per part | 28.803 | 3.214 | 8.961 | 8.955 | 120/120 | 0 | 4.561 |
| 9–32 per part | 29.336 | 4.619 | 6.354 | 6.349 | 96/96 | 0 | 3.882 |
| One or two clients | 6.855 | 3.221 | 2.129 | 2.127 | 144/144 | 0 | 1.196 |
| Forced waves 4–8 clients | 6.649 | 3.212 | 2.070 | 2.068 | 120/120 | 0 | 1.385 |
| Forced waves 1–2 clients | 5.372 | 3.009 | 1.785 | 1.783 | 80/80 | 0 | 1.328 |
| Graph replay | 16.481 | 4.710 | 3.500 | 3.498 | 216/216 | 0 | 2.002 |
| Lower per-cell gain across eligible algorithms | 12.860 | 3.775 | 3.408 | 3.404 | 216/216 | 0 | 1.385 |

The primary result took 0.130 of serial wall time, at the edge of the predicted 0.13–0.40 range. The lower per-cell gain over the two algorithms is 3.404× overall. Where the proposed short kernel can be manually extended, the improvement over that alternative alone is 2.068×. This is the convolution stage only.

## Validation and limits

The standalone run uses the width-one, width-two and short shared-memory split kernels from aeca5ceaa. Compare every output and state byte, including guards. Independently validate the represented inputs with an FP64 convolution and exact trailing windows at every checkpoint. Modes vary uniform versus ragged segment lengths, exact in-place first states versus disjoint destinations and BF16-pair offsets. Width is the per-piece limit. Test 1, 2, 3, 7, 8, 11, 17, 25 and 32. The 1–2 client rows are controls outside dispatch.

The main timing includes launching the complete sequence and assembling the device packet in the proposed arm. Allocation, common caller validation, projection and recurrence are excluded. Both eager and graph groups contain 20 operations measured through synchronization. Timed alias cases continue from the state left by previous calls. Correctness is checked with restored inputs.

The forced-waves control takes the proposed independent short-row kernel and submits one grid for all first pieces, then one for each succeeding piece. It is defined only for the widths up to eight. The final row selects the lower strict speedup between these waves and the current per-piece implementation in every eligible cell, retaining the current comparison at longer widths. Graph replay is a separate measurement. The in-tree test exercises an invalid cross-client alias and all 12 snapshots against the CPU oracle.

The source was checked together with the other Qwen4 PLE drafts on the pending overlay above aeca5ceaa. GCC 15.2 syntax checks of the edited C++ files and CUDA 12.8 compilation of the touched CUDA sources for SM120a with MSVC passed. The cited measurements are the standalone runs. No full CTest or model-throughput result is claimed here.

## Reproduction

Run in the directory containing bench.cu on a machine with nvcc and a desktop RTX 5090. Each seed has its original CSV and diagnostics in the matching subdirectory.

~~~sh
PAIR_SEED=37011 bash run.sh 120a > 37011.csv
PAIR_SEED=41421 bash run.sh 120a > 41421.csv
~~~
