## Scope

The disk-backed Qwen4 engram path computes the same set of head rows in warm and gather_into. Each column currently revalidates the hash descriptor and constructs the same diagnostics. Each head also mixes the same two or three predecessor IDs as its siblings.

Accept a column count in the host hash helper. Validate once per block. Extend a running unsigned mix for each n-gram order and take the original per-head remainders. The two disk-stage loops now pass the whole block. The descriptor, EOS convention, sentinel handling, head ordering and device path stay unchanged.

## Results

The two timing columns are geometric means of the within-cell medians. Paired speedup takes the geometric mean of the per-cell median speedup. Strict uses the lower of that speedup and the ratio of the two medians in each cell. Win counts and floors use strict. Each cell has eleven randomized ABBA or BAAB pairs after warmup. Seeds 8071, 30343. Host-only timing. Seed 8071 used AMD Ryzen 7 7800X3D, seed 30343 used AMD EPYC 7542, generated inputs, operation-level wall times in microseconds. Each host ran the same shape set with its own inputs.

| Series | Before µs | After µs | Paired × | Strict × | ≥1.05× | Slower | Floor × |
|---|---:|---:|---:|---:|---:|---:|---:|
| All primary | 22.709 | 5.130 | 4.425 | 4.420 | 30/30 | 0 | 1.062 |
| Seed 8071 | 15.318 | 2.296 | 6.664 | 6.657 | 15/15 | 0 | 1.062 |
| Seed 30343 | 33.668 | 11.462 | 2.938 | 2.935 | 15/15 | 0 | 1.141 |
| 16–4096 columns | 69.760 | 12.108 | 5.754 | 5.752 | 22/22 | 0 | 3.144 |
| 2–8 columns | 1.461 | 0.545 | 2.677 | 2.674 | 6/6 | 0 | 1.717 |
| One column | 0.371 | 0.337 | 1.110 | 1.101 | 2/2 | 0 | 1.062 |
| Boundary controls | 22.758 | 5.214 | 4.359 | 4.357 | 120/120 | 0 | 1.053 |

The 16–4096-column result took 0.174 of baseline, inside the predicted 0.08–0.33 range. A singleton has almost nothing to amortize. The two hosts differ markedly, so report both.

## Validation and limits

This is host work only. The probes run on CPUs in two RTX 5090 systems. The primary cases use the 16 heads, vocabulary limits and trigram multipliers from the Qwen4-35B-A3B test fixture. For each column and head an independent loop reconstructs the mix and expected remainder, and checks both versions. Additional cases include EOS, missing predecessors, powers of two, large moduli and a 16-head bigram. Each measurement averages max(3, floor(256 / columns)) calls. The block result is also checked after timing.

The in-tree test extends ninferno_qwen4_ple_test with full-block comparisons against its existing row oracle. Neither the timed section nor speedup includes disk I/O, host-to-device transfer, table gathering or any GPU computation. This does not count towards the CUDA gains.

The source was checked together with the other Qwen4 PLE drafts on the pending overlay above aeca5ceaa. GCC 15.2 syntax checks of the edited C++ files and CUDA 12.8 compilation of the touched CUDA sources for SM120a with MSVC passed. The cited measurements are the standalone runs. No full CTest or model-throughput result is claimed here.

## Reproduction

Run in the directory containing bench.cu on a machine with nvcc and a desktop RTX 5090. Each seed has its original CSV and diagnostics in the matching subdirectory.

~~~sh
PAIR_SEED=8071 bash run.sh 120a > 8071.csv
PAIR_SEED=30343 bash run.sh 120a > 30343.csv
~~~
