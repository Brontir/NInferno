## Scope

This addresses qwen4_prefill_rows, the joint path excluded by #2971. Reading across a packed request boundary would import tokens belonging to the preceding request. The current code instead builds all three token positions on the host for every column and copies the windows and destination slots separately.

Supply just each prompt's offset, stop, two preceding tokens and destination slot. The device reads the already submitted token IDs and emits destination slots in the same grid. The host still needs two raw IDs at each captured frontier. Fetch those directly from the original row, translating the cut's packed position to that prompt's absolute offset.

The route requires a trigram table and two through eight clients. Other geometries keep host creation. Single calls and disk staging are unaffected.

## Results

The two timing columns are geometric means of the within-cell medians. Paired speedup takes the geometric mean of the per-cell median speedup. Strict uses the lower of that speedup and the ratio of the two medians in each cell. Win counts and floors use strict. Each cell has eleven randomized ABBA or BAAB pairs after warmup. Seeds 3919, 8663. NVIDIA RTX 5090 (170 SM, CUDA runtime 12.8), generated inputs, operation-level wall times in microseconds. The separate seed rows are repeated runs, not independent workload samples.

| Series | Before µs | After µs | Paired × | Strict × | ≥1.05× | Slower | Floor × |
|---|---:|---:|---:|---:|---:|---:|---:|
| All primary | 3.271 | 1.439 | 2.275 | 2.270 | 360/360 | 0 | 1.485 |
| Seed 3919 | 3.177 | 1.430 | 2.225 | 2.220 | 180/180 | 0 | 1.592 |
| Seed 8663 | 3.368 | 1.448 | 2.327 | 2.321 | 180/180 | 0 | 1.485 |
| T ≥ 512 | 4.203 | 1.476 | 2.851 | 2.843 | 200/200 | 0 | 1.875 |
| T < 512 | 2.392 | 1.394 | 1.716 | 1.713 | 160/160 | 0 | 1.485 |
| Prebuilt host control | 2.496 | 1.437 | 1.739 | 1.735 | 360/360 | 0 | 1.436 |

The long-input aggregate falls short of the prediction of at most 0.33 of baseline time. The short group lands inside the forecast. This passes the 1.05× acceptance rule but stays outside the 3× primary set.

## Validation and limits

The standalone probe covers 2, 3, 4, 6 and 8 rows at total lengths 8, 33, 127, 255, 512, 769, 1024, 2048 and 4096. Modes include empty and one-token prefixes, long prior context, singleton rows, ragged calls and inner captures. Check windows, slots, cut tokens, holes and guards against the host prompts. Both arms include tail extraction. The control assumes the two uploaded vectors already exist. The common token upload, arena allocations and consumer kernels are outside both arms. Each observation measures 32 calls through synchronization.

The in-tree test extends ninferno_qwen4_mtp_pack_test with hand-computed windows spanning three prompts. The full caller should also be exercised with ninferno_qwen4_exact_calls_test.

The source was checked together with the other Qwen4 PLE drafts on the pending overlay above aeca5ceaa. GCC 15.2 syntax checks of the edited C++ files and CUDA 12.8 compilation of the touched CUDA sources for SM120a with MSVC passed. The cited measurements are the standalone runs. No full CTest or model-throughput result is claimed here.

## Reproduction

Run in the directory containing bench.cu on a machine with nvcc and a desktop RTX 5090. Each seed has its original CSV and diagnostics in the matching subdirectory.

~~~sh
PAIR_SEED=3919 bash run.sh 120a > 3919.csv
PAIR_SEED=8663 bash run.sh 120a > 8663.csv
~~~
