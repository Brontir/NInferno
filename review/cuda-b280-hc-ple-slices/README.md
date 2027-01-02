# index the short Qwen4 PLE residual by stream

## Problem and scope

In src/models/qwen3_5/execution/text.cpp the HC residual has to be materialized before the PLE layer. For short grids the scalar FP32 materializer computes both the token and the stream by integer division for every element.

## Implementation

Make blockIdx.y the residual row, so the four streams of one token map to four adjacent grid rows. Each CTA writes an unmasked 256-column slice, with the original sigmoid and FP32 FMA. The existing wide shared-column path still wins dispatch first. Leave fractional rows and grid overflow to the old kernel. No buffer, PDL or API changes.

## Verification

The isolated runner excludes calls already handled by the shared-column path based on the real device SM count. Test both separate and aliased output at widths 1024 through 8192. Check exact FP32 bytes against the current kernel, tail guards and a scalar FP64 sigmoid and sum on every element. The op fixture also exercises a separate destination and a residual updated in place.

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 1.633 | 1.277 | 1.279× | 98/98 | 0 | 1.197× |
| RTX 3070 | 1.547 | 1.214 | 1.274× | 128/128 | 0 | 1.185× |
| RTX 3080 | 1.563 | 1.268 | 1.232× | 304/304 | 0 | 1.167× |
| RTX 3090 | 1.582 | 1.274 | 1.242× | 164/164 | 0 | 1.158× |
| RTX 4060 Ti | 1.285 | 1.059 | 1.213× | 224/224 | 0 | 1.146× |
| RTX 4070 Ti | 1.158 | 0.923 | 1.254× | 142/142 | 0 | 1.154× |
| RTX 5080 | 1.114 | 0.896 | 1.242× | 328/328 | 0 | 1.155× |
| RTX 5090 | 1.084 | 0.916 | 1.184× | 408/408 | 0 | 1.076× |
| All | 1.292 | 1.052 | 1.229× | 1796/1796 | 0 | 1.076× |

CUDA 12.8.93, isolated kernels from 09c65fda6, synthetic inputs. After warmup, each pair visits both arms in random order and again in reverse. Average the two CUDA event times per arm, then take the median ratio across pairs. The two time columns are separate geometric means of per-case medians in microseconds. The speedup column averages the paired ratios geometrically, weighting every GPU, shape and seed observation equally. Individual cases can fall below the aggregate. Timings are for warm graph replay.

A screening pass tried 32, 64, 128 and 256 threads and sharing a block value across streams. Smaller CTAs added overhead. Retain the incumbent block size and change only row ownership. The separate reference checks cover every element. Timed in-place graph launches mutate the same residual as in the actual caller; checks use identical resets before the first launch. This is a single PLE boundary, not a per-layer saving.

Compiled the production CUDA unit for SM120a and syntax-checked the modified C++ test. Isolated kernel evidence only. No full CTest or model throughput claim.

## Reproduce

Run in this directory on Linux with nvcc and a single GPU. Replace 86 by 89 for Ada or 120a for Blackwell. Use the seed and pair count in each raw file.

```bash
bash run.sh 86 1719 13 > run-1719.csv
bash run.sh 86 937 11 > run-937.csv
```

Case fields are H, T and in-place flag. The actual model uses the in-place flag. Each GPU covers its own eligible grid. Raw files include only the operation under review. The harness can exercise additional operations. No model weights or network access are required. The cells file contains one summary per candidate per case, including controls and slow cases.

### In-place subset

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 1.631 | 1.277 | 1.277× | 49/49 | 0 | 1.197× |
| RTX 3070 | 1.544 | 1.211 | 1.275× | 64/64 | 0 | 1.188× |
| RTX 3080 | 1.559 | 1.264 | 1.234× | 152/152 | 0 | 1.167× |
| RTX 3090 | 1.577 | 1.270 | 1.242× | 82/82 | 0 | 1.158× |
| RTX 4060 Ti | 1.284 | 1.058 | 1.213× | 112/112 | 0 | 1.147× |
| RTX 4070 Ti | 1.157 | 0.923 | 1.253× | 71/71 | 0 | 1.154× |
| RTX 5080 | 1.113 | 0.895 | 1.243× | 164/164 | 0 | 1.155× |
| RTX 5090 | 1.082 | 0.913 | 1.185× | 204/204 | 0 | 1.086× |
| All | 1.290 | 1.050 | 1.229× | 898/898 | 0 | 1.086× |
