# gather the eight vision residual subtrees in one warp

## Problem and scope

At D=768 and 1024 the fused Qwen vision residual update and LayerNorm repeatedly write partial moments back to shared memory. Only the leading warp needs the last 32 moments.

## Implementation

Each lane of warp zero reads eight equally spaced pairs and joins them in registers in 128, 64, 32 order. Preserve the final shuffle tree and the two BF16 roundings on the residual. Read the gain and bias alongside the residual before the barrier. The 1152 path stays warp-local.

## Verification

For every case, compare X and Y bit for bit with the original on nonzero branches. Independently recompute the rounded residual on CPU and verify the normalized values against double precision. For timed graph replays use zero branch and branch bias so the in-place input stays stationary. This measures the same instructions, with the possible cache effects of zero data. Test 1 to 4096 image tokens at both registered widths.

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 6.952 | 6.067 | 1.146× | 22/32 | 0 | 1.007× |
| RTX 3080 | 5.379 | 4.600 | 1.169× | 24/32 | 0 | 1.007× |
| RTX 4060 Ti | 4.287 | 3.545 | 1.209× | 32/32 | 0 | 1.124× |
| RTX 5080 | 3.357 | 2.698 | 1.244× | 32/32 | 0 | 1.114× |
| RTX 5090 | 3.251 | 2.595 | 1.253× | 32/32 | 0 | 1.121× |
| All | 4.452 | 3.699 | 1.204× | 142/160 | 0 | 1.007× |

CUDA 12.8.93, isolated kernels from 09c65fda6, synthetic inputs. After warmup, each pair visits both arms in random order and again in reverse. Average the two CUDA event times per arm, then take the median ratio across pairs. The two time columns are separate geometric means of per-case medians in microseconds. The speedup column averages the paired ratios geometrically, weighting every GPU, shape and seed observation equally. Individual cases can fall below the aggregate. Timings are for warm graph replay.

An alternative 128-thread mapping that retained two partial subtrees per lane slowed small grids. The attached CSV retains the two 256-thread arms, and the table reports only the proposed one.

The CUDA translation unit compiled locally for SM75, SM89 and SM120a. A standalone linked build of tests/ops/test_layer_norm.cpp with both vision changes applied passed on RTX 3080, 4060 Ti and 5080. See the engine-test script in the kit for the link command. Timings isolate this patch against stock. Full CTest and serving throughput remain unmeasured.

## Reproduce

Run in this directory on Linux with nvcc and a single GPU. Replace 86 by 89 for Ada or 120a for Blackwell. Use the seed and pair count in each raw file.

```bash
bash run.sh 86 7387 9 > run-7387.csv
bash run.sh 86 93051 11 > run-93051.csv
```

Case = width, rows, nearly constant. Candidate early preloads affine inputs, roots leaves their loads in the output loop. Raw files include only the operation under review. The harness can exercise additional operations. No model weights or network access are required. The cells file contains one summary per candidate per case, including controls and slow cases.
