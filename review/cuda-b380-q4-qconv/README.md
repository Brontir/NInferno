## Scope

The existing prefill path for Qwen4-35B-A3B calls causal_conv1d_silu_split once per independent row at each GDN layer. Each launch processes a short BF16 window and publishes three history columns along with Q, K and V. Width one and two have standalone specialized kernels. Larger short widths use a shared-memory launch per row.

Use one grid across independent rows. Each lane retains one channel in registers, multiplies the four taps in the original order, applies the same FP32 SiLU, stores BF16 in the three destinations and publishes the trailing three inputs. Reading each initial triple before its stores preserves exact in-place aliasing. Keep the PDL trigger.

The caller requires Qwen4 joint prefill with four through eight clients, one segment per client and lengths one through eight. The operator requires a BF16 split of 2048 / 2048 / 4096 and checks all output histories against other histories. A dependency, a checkpoint or unsupported geometry retains the serial path. The in-tree validation tests include a cross-row dependency that must be refused.

## Results

The two timing columns are geometric means of the within-cell medians. Paired speedup takes the geometric mean of the per-cell median speedup. Strict uses the lower of that speedup and the ratio of the two medians in each cell. Win counts and floors use strict. Each cell has eleven randomized ABBA or BAAB pairs after warmup. Seeds 3919, 312799. NVIDIA RTX 5090 (170 SM, CUDA runtime 12.8), generated inputs, operation-level wall times in microseconds. The separate seed rows are repeated runs, not independent workload samples.

| Series | Before µs | After µs | Paired × | Strict × | ≥1.05× | Slower | Floor × |
|---|---:|---:|---:|---:|---:|---:|---:|
| All primary | 11.391 | 2.387 | 4.771 | 4.767 | 360/360 | 0 | 2.093 |
| Seed 3919 | 16.921 | 3.009 | 5.624 | 5.619 | 180/180 | 0 | 3.777 |
| Seed 312799 | 7.668 | 1.894 | 4.047 | 4.044 | 180/180 | 0 | 2.093 |
| Four-way | 7.882 | 2.346 | 3.357 | 3.354 | 72/72 | 0 | 2.093 |
| Eight-way | 15.557 | 2.438 | 6.383 | 6.377 | 72/72 | 0 | 3.802 |
| 2–3 row control | 4.873 | 2.300 | 2.120 | 2.116 | 143/144 | 0 | 1.048 |
| Graph 2–8 rows | 6.862 | 2.924 | 2.347 | 2.346 | 482/504 | 0 | 1.001 |

The observed fraction of serial time was 0.21, inside the predicted 0.15–0.33 range. Host launch costs vary appreciably. The two-run aggregate is not a per-cell guarantee. The graph control has little margin at its floor.

## Validation and limits

The standalone probe times the full convolution launch sequence on resident QKV including row packing in the combined arm. It uses the actual width-one, width-two and short shared-memory CUDA kernels from aeca5ceaa. Tensor validation, selection in TextContext, projection and the dependent recurrence are outside the timed interval. No benefit from reduced host validation is assumed. The graph control covers two through eight clients and does not model concurrent PDL consumers.

For 4–8 clients test length bounds 1, 2, 3, 4, 6, 8 with six modes covering uniform and ragged lengths, disjoint or exactly aliased histories and offsets by a BF16 pair. Compare every output and state byte to stock, then compare the represented inputs with an independent FP64 convolution and exact trailing windows. The separate 2–3 row control does not select the new route in production. The additional test in test_causal_conv1d_silu.cpp compares the operator with the existing CPU oracle on mixed prompt lengths.

The source was checked together with the other Qwen4 PLE drafts on the pending overlay above aeca5ceaa. GCC 15.2 syntax checks of the edited C++ files and CUDA 12.8 compilation of the touched CUDA sources for SM120a with MSVC passed. The cited measurements are the standalone runs. No full CTest or model-throughput result is claimed here.

## Reproduction

Run in the directory containing bench.cu on a machine with nvcc and a desktop RTX 5090. Each seed has its original CSV and diagnostics in the matching subdirectory.

~~~sh
PAIR_SEED=3919 bash run.sh 120a > 3919.csv
PAIR_SEED=312799 bash run.sh 120a > 312799.csv
~~~
