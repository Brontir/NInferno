# Additional PLE checks

These are additional measurements, excluded from the per-PR totals. Repeated graph measurements are paired medians following the method in the corresponding proposal. Each measurement checks the results before timing. These operators and the short history branches are exercised with generated tensors.

## #2894

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 2080 Ti | 13.118 | 9.000 | 1.458× | 128/128 | 0 | 1.362× |
| RTX 3070 | 11.481 | 7.386 | 1.555× | 128/128 | 0 | 1.206× |
| RTX 4070 Ti | 7.195 | 5.088 | 1.414× | 128/128 | 0 | 1.108× |
| RTX 5070 Ti | 15.749 | 10.398 | 1.515× | 128/128 | 0 | 1.251× |
| All | 11.430 | 7.701 | 1.484× | 512/512 | 0 | 1.108× |

11.430 to 7.701 µs, 1.484×, 512/512 at 1.05× or better, 0 slower, minimum 1.108×.

Run in `de1` with CUDA 12.8.1. Set sm to 75, 86, 89 or 120a.

~~~bash
bash run.sh "$sm" 99817 11 > replay.csv
~~~

## #2895

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 2080 Ti | 233.144 | 136.411 | 1.710× | 56/56 | 0 | 1.603× |
| RTX 3060 | 575.921 | 262.455 | 2.194× | 56/56 | 0 | 2.132× |
| RTX 4070 Ti | 125.911 | 61.444 | 2.050× | 56/56 | 0 | 1.294× |
| RTX 5070 Ti | 295.080 | 97.861 | 3.015× | 56/56 | 0 | 2.802× |
| All | 265.765 | 121.129 | 2.194× | 224/224 | 0 | 1.294× |

265.765 to 121.129 µs, 2.194×, 224/224 at 1.05× or better, 0 slower, minimum 1.294×.

Run in `pr1` with CUDA 12.8.1. Set sm to 75, 86, 89 or 120a.

~~~bash
bash run.sh "$sm" 438917 9 > replay.csv
~~~

## Joint #2894 and #2895 check

Applied both changes to the earlier combined worktree and ran the post stage cases from the production PLE operator test. For a replay replace main in tests/ops/test_qwen4_ple.cpp with joint/entry.txt, copy probe.cpp and the script to the source root, and add the CMake generated registry directory to the nvcc include path. The probe queries physical SM count, cache size and occupancy. It exercises normal dispatch and a simulated weight walk holding the maximum allowed SMs, leaving a single SM for the test. This is a dispatch stress check. It does not execute a concurrent weight walk. The first standalone version had unresolved device probe symbols. The logs here come from the linked version.

- RTX 2080 Ti passed both runs.
- RTX 3060 passed both runs.
- RTX 4070 Ti passed both runs.
- RTX 5070 Ti passed both runs.
