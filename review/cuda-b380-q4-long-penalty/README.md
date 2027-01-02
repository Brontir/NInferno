## Scope

The existing request setup builds and uploads an entire dense penalty table. The pending short-prompt implementation stops at 4096 IDs. For longer prompts and resumed requests the host pays for both a full clear and random scatter before the dense upload.

Upload the IDs once into a scoped slice of the existing device arena. Clear the destination lane and let a warp group equal tokens. A ballot partitions its members at the prompt/answer boundary. Its leader ORs the history flag when appropriate and adds just the number of answer occurrences. Even when all tokens are identical the low bits cannot carry into the history flag. Older devices can use the same staged input without grouping.

For a domain V of at least 65536, accept 4097 through floor(V/4) input IDs. This bounds the transfer to a quarter of the dense lane. Other cases and insufficient scratch retain the current setup. The hook is shared by the Qwen runtime and does not check GPU or model names. Merge the short-list proposal by trying its path when this function returns false.

## Results

The two timing columns are geometric means of the within-cell medians. Paired speedup takes the geometric mean of the per-cell median speedup. Strict uses the lower of that speedup and the ratio of the two medians in each cell. Win counts and floors use strict. Each cell has eleven randomized ABBA or BAAB pairs after warmup. Seeds 3919, 9641. NVIDIA RTX 5090 (170 SM, CUDA runtime 12.8), generated inputs, operation-level wall times in microseconds. The separate seed rows are repeated runs, not independent workload samples.

| Series | Before µs | After µs | Paired × | Strict × | ≥1.05× | Slower | Floor × |
|---|---:|---:|---:|---:|---:|---:|---:|
| All primary | 92.213 | 11.294 | 8.169 | 8.158 | 224/224 | 0 | 2.261 |
| Seed 3919 | 57.354 | 9.199 | 6.241 | 6.230 | 112/112 | 0 | 2.261 |
| Seed 9641 | 148.258 | 13.866 | 10.692 | 10.683 | 112/112 | 0 | 4.505 |
| V=248077 and 248320 | 109.415 | 11.888 | 9.208 | 9.196 | 192/192 | 0 | 2.698 |
| V=65536 control | 33.043 | 8.301 | 3.982 | 3.977 | 32/32 | 0 | 2.261 |
| N=4097–16384 | 76.237 | 8.501 | 8.970 | 8.959 | 144/144 | 0 | 2.261 |
| N>16384 | 129.872 | 18.832 | 6.903 | 6.892 | 80/80 | 0 | 2.698 |
| parameter controls | 43.410 | 11.313 | 3.837 | 3.833 | 224/224 | 0 | 1.826 |
| prebuilt controls | 50.680 | 11.288 | 4.492 | 4.486 | 224/224 | 0 | 1.459 |
| outer controls | 117.173 | 13.010 | 9.015 | 9.002 | 32/32 | 0 | 2.725 |

The aggregate took 0.122 of baseline within the predicted 0.06–0.32 range. The staged variant also beat the extended 768-word transport in all active cells. Host speed and PCIe traffic materially affect the gain. This is once-per-request sampling setup for penalties, with no claim about model throughput.

## Validation and limits

The standalone run compares the entire histogram build plus pageable upload to the uploaded-ID path. Include the same per-call clear, one ID transfer and the histogram kernel in the proposed time. Allocation, workspace selection, the subsequent sampling config copy, and actual draws are outside both arms. Each group contains six calls through synchronization.

Test vocabulary widths 248077 and 248320 around the Qwen4 head, with 65536 as the smaller-domain control. Cover 4096 and 4097, irregular lengths including 4601, 7871, 13729, 21793 and 47999, and both sides of the upper bound. Patterns are random IDs, all duplicates split across prompt and answer, clustered answer-only and mixed with invalid tokens. All target and neighbouring lane bytes and both ends of staging are checked. The in-tree ninferno_long_penalty_test includes a nonempty arena and checks its restoration.

The parameter control removes the 4096 cutoff in the pending implementation, then submits as many 768-word launches as necessary. This compares against an actual extended short implementation, independent of the existing dense baseline. The prebuilt control only uploads a dense host table. Outer controls time the staged variant against dense even outside the proposed dispatch. These include the 4096 boundary, where the pending short implementation remains applicable.

The two long sampling setup drafts were checked together on the pending overlay above aeca5ceaa. GCC 15.2 syntax checks of the edited C++ files and CUDA 12.8 compilation of the touched CUDA sources for SM120a with MSVC passed. The cited measurements are the standalone runs. No full CTest or model-throughput result is claimed here.

## Reproduction

Run in the directory containing bench.cu on a machine with nvcc and a desktop RTX 5090. Each seed has its original CSV and diagnostics in the matching subdirectory.

~~~sh
PAIR_SEED=3919 bash run.sh 120a > 3919.csv
PAIR_SEED=9641 bash run.sh 120a > 9641.csv
~~~
