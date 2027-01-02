## Scope

An interior checkpoint makes adjacent PLE segments dependent. They cannot use the disjoint-history operation in #2990. On Qwen4-35B-A3B the existing execution loop runs each segment separately and copies nine 8192-wide FP32 planes to start every continuation.

All intermediate convolution histories can instead be reconstructed from the **original** nine planes and the normalized inputs at and before the cut. Reuse the production per-stream reduction, preserving its order. In the convolution launch a CTA covers 32 channels and all three dilation residues across up to 18 consecutive columns. The first tile stages all old planes before any store because a one-token cut changes the owning residue. Later tiles read only immutable values and gate factors. The first tile writes all nine planes at each cut, indexed relative to that prompt's own origin.

The host requires an actual interior checkpoint, hidden width 2048, at most eight rows, at most three segments per row and lengths 1 through 127. Histories must be distinct and no speculative record or tree can be active. Plain independent prompts keep their route. The existing per-piece implementation covers the remaining shapes.

## Results

The two timing columns are geometric means of the within-cell medians. Paired speedup takes the geometric mean of the per-cell median speedup. Strict uses the lower of that speedup and the ratio of the two medians in each cell. Win counts and floors use strict. Each cell has eleven randomized ABBA or BAAB pairs after warmup. Seeds 9997, 7311. NVIDIA RTX 5090 (170 SM, CUDA runtime 12.8), generated inputs, operation-level wall times in microseconds. The separate seed rows are repeated runs, not independent workload samples.

| Series | Before µs | After µs | Paired × | Strict × | ≥1.05× | Slower | Floor × |
|---|---:|---:|---:|---:|---:|---:|---:|
| All primary | 47.270 | 9.597 | 4.926 | 4.924 | 432/432 | 0 | 1.688 |
| Seed 7311 | 46.671 | 9.428 | 4.952 | 4.948 | 216/216 | 0 | 1.688 |
| Seed 9997 | 47.877 | 9.768 | 4.901 | 4.899 | 216/216 | 0 | 1.693 |
| 3–8 pieces, width ≤ 64 | 44.311 | 7.971 | 5.560 | 5.557 | 280/280 | 0 | 2.387 |
| Two pieces | 24.372 | 7.664 | 3.181 | 3.179 | 72/72 | 0 | 1.688 |
| Width > 64 | 94.010 | 20.407 | 4.606 | 4.604 | 96/96 | 0 | 3.185 |
| Disjoint residual control | 46.749 | 9.506 | 4.919 | 4.916 | 216/216 | 0 | 1.705 |

Across three to eight segments with width up to 64 the strict ratio was 5.557×, within the predicted time interval. The two-piece series has less room. Its floor is 1.688×. The serial comparison validates the capture mapping bit for bit but does not independently validate model mathematics.

## Validation and limits

The probe uses the actual cooperative PLE kernel from aeca5ceaa, the same occupancy ceiling without a weight-walk companion, the existing stream reduction and the new capture sweep. It compares all residual bytes, all history bytes and an extra guard plane. The timed operation includes intermediate device copies. The descriptor and occupancy calculations and common caller validation are outside the timed interval. Initial history and residuals are restored outside each observation. The primary rows are in-place. The disjoint-output runs are controls.

Clients and piece counts are 1/2, 1/3, 2/3, 2/4, 3/6 and 4/8. Width is a per-segment bound of 1, 3, 7, 9, 16, 32, 64, 96 or 127. Modes vary uniform versus ragged segmentation, column stride and in-place versus separate output. The new in-tree ninferno_qwen4_ple_test case covers cuts after one and four tokens and a second independent row. It checks every snapshot against the serial call sequence.

The source was checked together with the other Qwen4 PLE drafts on the pending overlay above aeca5ceaa. GCC 15.2 syntax checks of the edited C++ files and CUDA 12.8 compilation of the touched CUDA sources for SM120a with MSVC passed. The cited measurements are the standalone runs. No full CTest or model-throughput result is claimed here.

## Reproduction

Run in the directory containing bench.cu on a machine with nvcc and a desktop RTX 5090. Each seed has its original CSV and diagnostics in the matching subdirectory.

~~~sh
PAIR_SEED=9997 bash run.sh 120a > 9997.csv
PAIR_SEED=7311 bash run.sh 120a > 7311.csv
~~~
