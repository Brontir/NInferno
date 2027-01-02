## Scope

Every independent Qwen4 prompt currently launches a preparation and a recurrence at every GDN layer. On RTX 5090 the one-chunk Qwen4-35B-A3B case has 32 preparation blocks and 128 full-width recurrence blocks. Even a single wave of 170 SMs is only partially occupied.

Use one y-coordinate per prompt and a separate packet per head per row. Retain the same normalization, solved triangles, zero padding, full-width loading block, tile width and state rounding. The producer grid fills each row's packets before the consumer grid starts. The host gives the kernels a by-value descriptor, and a scoped slice of the existing workspace holds the packets.

Only the speed-profile prefill route at 16/32 heads, 4–8 rows, and 1–16 columns per row participates. The usual value-tile choice must be 32 and a single client's full-width grid must fit one SM wave. If the arena cannot hold all packets, or any intermediate checkpoint, inter-row write dependency or invariant route is present, the caller retains the original per-part path. No new workspace reservation.

## Results

The two timing columns are geometric means of the within-cell medians. Paired speedup takes the geometric mean of the per-cell median speedup. Strict uses the lower of that speedup and the ratio of the two medians in each cell. Win counts and floors use strict. Each cell has eleven randomized ABBA or BAAB pairs after warmup. Seeds 3919, 4471, 7331. NVIDIA RTX 5090 (170 SM, CUDA runtime 12.8), generated inputs, operation-level wall times in microseconds. The separate seed rows are repeated runs, not independent workload samples.

| Series | Before µs | After µs | Paired × | Strict × | ≥1.05× | Slower | Floor × |
|---|---:|---:|---:|---:|---:|---:|---:|
| All primary | 34.344 | 12.792 | 2.686 | 2.684 | 162/162 | 0 | 2.105 |
| Seed 3919 | 29.088 | 11.896 | 2.445 | 2.445 | 54/54 | 0 | 2.129 |
| Seed 4471 | 47.417 | 14.482 | 3.275 | 3.274 | 54/54 | 0 | 2.644 |
| Seed 7331 | 29.370 | 12.150 | 2.419 | 2.416 | 54/54 | 0 | 2.105 |
| Prepare only | 16.160 | 3.267 | 4.949 | 4.945 | 162/162 | 0 | 3.311 |
| Four rows | 23.899 | 10.414 | 2.296 | 2.295 | 54/54 | 0 | 2.105 |
| Eight rows | 47.500 | 15.114 | 3.143 | 3.142 | 54/54 | 0 | 2.734 |
| Two-row control | 12.122 | 7.527 | 1.610 | 1.609 | 54/54 | 0 | 1.517 |
| Graph replay, 8 rows | 40.436 | 15.622 | 2.589 | 2.588 | 54/54 | 0 | 2.479 |
| private32 controls | 34.418 | 12.827 | 2.683 | 2.682 | 162/162 | 0 | 2.056 |
| private64 controls | 34.416 | 12.793 | 2.690 | 2.689 | 162/162 | 0 | 2.148 |

The two-grid operation took 0.372 of the serial time, inside the predicted 0.25–0.65 interval. Its 2.684× strict gain is below 3×. Preparation alone took 0.202 of serial, within the predicted 0.13–0.32. The 4.945× figure applies only to preparation. The private alternatives do not justify another arithmetic path.

## Validation and limits

The standalone benchmark compiles the original SM120a preparation and recurrence from aeca5ceaa and the grouped kernels, with the same project math helpers. Compare every byte of the Q/K packets, solved controls, BF16 outputs and state across FP32, BF16 and FP16 storage. The correctness pass includes exact source/destination aliasing as well as separate states. The repeated timings use distinct states and fixed inputs. One case per row count is ragged and uses columns=0 as the CSV label. Uniform lengths are 1, 3, 7, 12 and 16. The two-row control is outside dispatch.

The primary operation includes every preparation and state transition launch. The preparation-only table compares all preparation launches and omits the consumer on both sides. Timings use 20 operations per sample, 32 for preparation-only and 16 for private controls. The descriptor, validation, scratch binding and dynamic-memory attributes are prepared before timing. No graph replay speed is included in the primary aggregate. The test in test_gated_delta_net.cpp additionally exercises dependency and invariant-route rejection.

The source was checked together with the other Qwen4 PLE drafts on the pending overlay above aeca5ceaa. GCC 15.2 syntax checks of the edited C++ files and CUDA 12.8 compilation of the touched CUDA sources for SM120a with MSVC passed. The cited measurements are the standalone runs. No full CTest or model-throughput result is claimed here.

## Reproduction

Run in the directory containing bench.cu on a machine with nvcc and a desktop RTX 5090. Each seed has its original CSV and diagnostics in the matching subdirectory.

~~~sh
PAIR_SEED=3919 bash run.sh 120a > 3919.csv
PAIR_SEED=4471 bash run.sh 120a > 4471.csv
PAIR_SEED=7331 bash run.sh 120a > 7331.csv
~~~
