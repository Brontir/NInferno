## Scope

Qwen4's checkpointed and joint prefill submit three one-thread kernels for each state piece. They publish its home, destination slot and committed length. Every destination is an existing scalar with independent storage. Its consumer runs only after all pieces have been built.

Pass up to eight triples as one by-value CUDA argument. A warp writes just the live words and the caller flushes each full slab and the final remainder. Allocations, offsets, stream order, the QSA consumers and checkpoint ownership are unchanged. No constant-memory upload or new scratch storage is needed.

This is the metadata launch sequence in cut_qwen4_pieces, separate from the n-gram values and the actual convolution. A call with no pieces saves nothing.

## Results

The two timing columns are geometric means of the within-cell medians. Paired speedup takes the geometric mean of the per-cell median speedup. Strict uses the lower of that speedup and the ratio of the two medians in each cell. Win counts and floors use strict. Each cell has eleven randomized ABBA or BAAB pairs after warmup. Seeds 3919, 8663, 9997. NVIDIA RTX 5090 (170 SM, CUDA runtime 12.8), generated inputs, operation-level wall times in microseconds. The separate seed rows are repeated runs, not independent workload samples. Seeds 3919 and 8663 share a host.

| Series | Before µs | After µs | Paired × | Strict × | ≥1.05× | Slower | Floor × |
|---|---:|---:|---:|---:|---:|---:|---:|
| All primary | 32.732 | 2.464 | 13.281 | 13.259 | 117/117 | 0 | 2.867 |
| Seed 3919 | 24.924 | 1.874 | 13.294 | 13.289 | 39/39 | 0 | 2.867 |
| Seed 8663 | 24.952 | 1.863 | 13.386 | 13.379 | 39/39 | 0 | 2.882 |
| Seed 9997 | 56.389 | 4.285 | 13.162 | 13.111 | 39/39 | 0 | 2.876 |
| 2–8 pieces | 23.389 | 1.803 | 12.979 | 12.945 | 63/63 | 0 | 5.668 |
| One piece | 5.179 | 1.780 | 2.899 | 2.898 | 9/9 | 0 | 2.867 |
| 9–24 pieces | 75.766 | 4.074 | 18.596 | 18.586 | 45/45 | 0 | 12.859 |
| Graph replay | 12.215 | 2.717 | 4.495 | 4.493 | 117/117 | 0 | 1.154 |

The measured two-to-eight-piece time lies within the predicted 0.06–0.33 fraction. A one-piece call still benefits but can fall below 3×. Graph replay has much less launch overhead to remove.

## Validation and limits

The standalone probe uses the stock set_i32_scalar_kernel and the proposed launcher. Three displacements, 256-byte spacing, 1–9, 13, 16, 17 and 24 pieces. Every destination, unused gap and guard is compared with independently assigned integer values. Measurements exclude allocation and piece discovery in both arms. Eager wall time includes packing and synchronized completion of 48 publications. Graph replay is a separate 96-iteration control.

The in-tree test extends ninferno_qwen4_mtp_pack_test with short and full metadata slabs and untouched gaps. Run it alongside ninferno_qwen4_exact_calls_test to exercise the prompt caller.

The source was checked together with the other Qwen4 PLE drafts on the pending overlay above aeca5ceaa. GCC 15.2 syntax checks of the edited C++ files and CUDA 12.8 compilation of the touched CUDA sources for SM120a with MSVC passed. The cited measurements are the standalone runs. No full CTest or model-throughput result is claimed here.

## Reproduction

Run in the directory containing bench.cu on a machine with nvcc and a desktop RTX 5090. Each seed has its original CSV and diagnostics in the matching subdirectory.

~~~sh
PAIR_SEED=3919 bash run.sh 120a > 3919.csv
PAIR_SEED=8663 bash run.sh 120a > 8663.csv
PAIR_SEED=9997 bash run.sh 120a > 9997.csv
~~~
