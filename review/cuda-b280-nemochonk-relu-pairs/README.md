# square two native BF16 pairs per lane in unclamped Mistral 5 Nano prompts

## Problem and scope

The Mistral 5 Nano shared and shortcut MLP dispatches one lane per BF16 scalar, widens to FP32 and evaluates the clamp predicate even for an unclamped checkpoint.

## Implementation

Assign each lane one aligned group of four channels. Apply maximum and square directly to two BF16 pairs. Preserve the scalar fallback for positive or NaN clamp, misaligned starts, partial packets, pre-SM80 builds and grids with fewer than 256 full CTAs after packing. This only helps checkpoints using the plain squared rectifier.

## Verification

Verify the complete BF16 input domain, including NaNs, signed zeros and subnormals, against the scalar kernel. Include random finite packets with a separate host scalar check. Verify the untouched region after the first launch. Refill the buffers before the timed region, then cycle over distinct slabs per graph node so repeated squaring cannot collapse the distribution. The repo test compares all 65536 patterns to the one-element longer scalar call.

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 24.998 | 19.146 | 1.306× | 32/32 | 0 | 1.182× |
| RTX 3080 | 10.879 | 9.656 | 1.127× | 64/64 | 0 | 1.073× |
| RTX 4060 Ti | 19.979 | 17.256 | 1.158× | 61/64 | 2 | 0.991× |
| RTX 5060 Ti | 15.072 | 10.645 | 1.417× | 32/32 | 0 | 1.244× |
| RTX 5070 Ti | 9.118 | 5.739 | 1.588× | 32/32 | 0 | 1.192× |
| RTX 5080 | 3.896 | 2.406 | 1.619× | 96/96 | 0 | 1.300× |
| RTX 5090 | 2.685 | 1.899 | 1.414× | 96/96 | 0 | 1.124× |
| All | 7.359 | 5.371 | 1.370× | 413/416 | 2 | 0.991× |

Controls, reported separately

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 5.162 | 4.386 | 1.177× | 74/110 | 27 | 0.783× |
| RTX 3080 | 2.753 | 2.640 | 1.043× | 105/220 | 79 | 0.644× |
| RTX 4060 Ti | 2.724 | 2.463 | 1.106× | 139/220 | 54 | 0.754× |
| RTX 5060 Ti | 2.288 | 1.964 | 1.164× | 67/110 | 36 | 0.731× |
| RTX 5070 Ti | 3.126 | 2.951 | 1.059× | 48/110 | 42 | 0.627× |
| RTX 5080 | 1.473 | 1.409 | 1.045× | 154/330 | 120 | 0.640× |
| RTX 5090 | 1.242 | 1.271 | 0.977× | 88/330 | 147 | 0.600× |
| All | 2.069 | 1.957 | 1.057× | 675/1430 | 505 | 0.600× |

CUDA 12.8.93, isolated kernels from 09c65fda6, synthetic inputs. After warmup, each pair visits both arms in random order and again in reverse. Average the two CUDA event times per arm, then take the median ratio across pairs. The two time columns are separate geometric means of per-case medians in microseconds. The speedup column averages the paired ratios geometrically, weighting every GPU, shape and seed observation equally. Individual cases can fall below the aggregate. The graph is warmed before timing. A device copy initializes each input slab before the start event.

Eight channels per thread lost parallelism. Packing the capped route showed mixed results and is not included. The controls include that rejected trial and small inputs. Only the activation is timed. Inputs for each timed step are reset outside the event interval.

Compiled the production CUDA unit for SM120a and syntax-checked the modified C++ test. Isolated kernel evidence only. No full CTest or model throughput claim.

## Reproduce

Run in this directory on Linux with nvcc and a single GPU. Replace 86 by 89 for Ada or 120a for Blackwell. Use the seed and pair count in each raw file.

```bash
bash run.sh 86 52937 11 > run-52937.csv
bash run.sh 86 72109 11 > run-72109.csv
bash run.sh 86 72511 11 > run-72511.csv
```

Case fields are width, tokens and tanh cap. The test-only template instantiates Pairs=2. The shipped code spells out this instantiation and discards the clamp arm. The capped controls measure keeping tanh and batching only its loads. The benchmark restores fresh inputs before each timed graph. Raw files include only the operation under review. The harness can exercise additional operations. No model weights or network access are required. The cells file contains one summary per candidate per case, including controls and slow cases.

I also linked the actual engine test for the wide residual and the exhaustive BF16 check against a local integration of #2875 at dd537cf9f plus the later drafts through #2886 and this change. It passed on RTX 3080, RTX 4060 Ti, RTX 5080, RTX 5090. The first build kit omitted the vendored JSON header. These runs include it and use the repository test file, production translation unit, and required core sources. The linked test is separate from the timing harness.
