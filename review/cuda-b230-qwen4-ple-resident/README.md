# read all four Qwen4 PLE residual streams before writing

## Problem and scope

src/models/qwen3_5/execution/text.cpp materializes a pending combine immediately before the PLE. The in-place path converts a flat FP32 offset into a token, stream and channel. Each block sample serves four streams.

## Implementation

Issue four prior residual loads per thread, share the block sample, then update the same four locations. A grid coordinate and a bounded token loop replace dynamic quotient and remainder. Each stream still uses its own sigmoid and FP32 FMA. Keep the previous launch for fewer than two blocks per SM, and for disjoint buffers.

## Verification

Bytewise comparison including both guards after a single update. The timed graph repeatedly updates the same allocations, so it measures the memory schedule only. Swept 1024–6144 channels, token counts through 513, tails and both sides of the launch threshold. Added FP64-reference test inputs covering in-place and disjoint output. The primary rows refer to rolling addresses. A rotating replay is a cache sensitivity check, not a serving trace.

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 15.492 | 14.110 | 1.098× | 116/116 | 0 | 1.062× |
| RTX 3080 | 11.289 | 10.356 | 1.091× | 98/103 | 0 | 1.043× |
| RTX 4060 Ti | 18.293 | 17.233 | 1.062× | 46/114 | 11 | 0.973× |
| RTX 5080 | 8.563 | 7.673 | 1.116× | 78/100 | 0 | 1.010× |
| RTX 5090 | 6.886 | 6.041 | 1.140× | 71/84 | 0 | 1.007× |
| All | 11.793 | 10.737 | 1.099× | 409/517 | 11 | 0.973× |

Controls, reported separately

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 9.175 | 6.927 | 1.325× | 122/149 | 1 | 0.995× |
| RTX 3080 | 5.906 | 4.508 | 1.310× | 108/147 | 0 | 1.000× |
| RTX 4060 Ti | 5.625 | 3.623 | 1.553× | 115/148 | 3 | 0.994× |
| RTX 5080 | 3.329 | 2.465 | 1.351× | 106/149 | 16 | 0.989× |
| RTX 5090 | 2.738 | 2.296 | 1.192× | 90/150 | 27 | 0.979× |
| All | 4.876 | 3.637 | 1.341× | 541/743 | 47 | 0.979× |

CUDA 12.8.93, isolated kernels from 81784a18b, synthetic inputs. After warmup, each pair visits both arms in random order and again in reverse. Average the two CUDA event times per arm, then take the median ratio across pairs. The two time columns are separate geometric means of per-case medians in microseconds. The speedup column averages the paired ratios geometrically, weighting every GPU, shape and seed observation equally. Individual cases can fall below the aggregate. The graph is warmed up in both address regimes.

Rotating buffers is the primary comparison. The graph cycles through distinct in-place FP32 residual and BF16 input addresses, targeting more than twice the L2 capacity (up to 256 sets). Injection coefficients are reused. The secondary table combines same-address launches and below-threshold controls. With same-address replay on active cases the geometric speedup was 1.489×. In a separate screen, issuing a store before all inputs were loaded lost up to 36% in rotating replay. The proposed kernel reads all four streams up front.

The production CUDA translation unit compiled locally for SM89 and SM120a. The changed C++ tests passed a syntax check. Full linked CTest and serving throughput have not been measured.

## Reproduce

Run in this directory on Linux with nvcc and a single GPU. Replace 86 by 89 for Ada or 120a for Blackwell. Use the seed and pair count in each raw file.

```bash
bash run.sh 86 82389 11 > run-82389.csv
```

Case fields are width, tokens, SM count, L2 bytes and ring length. The rolling operation has a graph step per ring entry. The warm arm uses one address. Compare reg to stock. The same arm is a fallback control. Raw files include only the operation under review. The harness can exercise additional operations. No model weights or network access are required. The cells file contains one summary per candidate per case, including controls and slow cases.
\n## Same-address replay on admitted shapes\n\n| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 13.526 | 9.598 | 1.410× | 122/122 | 0 | 1.067× |
| RTX 3080 | 8.826 | 6.136 | 1.439× | 108/109 | 0 | 1.048× |
| RTX 4060 Ti | 7.963 | 4.627 | 1.721× | 115/120 | 0 | 1.007× |
| RTX 5080 | 4.971 | 3.259 | 1.527× | 106/106 | 0 | 1.170× |
| RTX 5090 | 4.247 | 3.170 | 1.340× | 90/90 | 0 | 1.158× |
| All | 7.529 | 5.057 | 1.489× | 541/547 | 0 | 1.007× |\n