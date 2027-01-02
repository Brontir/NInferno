# fan out the long NemoChonk GDP expansion by Householder step

## Problem and scope

In the GDP mixer, each token generates several GDN inputs. The short grid already splits steps. The long grid makes a 128-thread CTA issue the query, key, padded value, beta and decay operations for every step in sequence.

## Implementation

Split the step coordinate in grid Y and pack four heads into each block. A warp covers a whole 128-channel row in aligned groups of four BF16 elements. Only its first lane owns both logits. Keep the same FP32 sigmoid, softplus branch and exponential. Only non-recording calls with 2–4 steps, aligned planes, full value packets and at least 256 token-heads change. Preserve both layouts and the cap on grid Z. The separate verification record writer remains in place.

## Verification

The isolated runner uses the stock split/unsplit dispatch for every shape. All five outputs and their guards were compared bytewise. Independently validate every Q/K/V element and the zero padding against the source arrays, and every gate and beta against a double host computation. Include 12–48 heads, 2–4 steps, value widths 64 and 128, and T up to 512. The op fixture adds neighbors of the transition at H24. Controls force the new implementation below the switch.

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 16.815 | 12.489 | 1.346× | 210/220 | 0 | 1.040× |
| RTX 3070 | 12.334 | 8.863 | 1.392× | 164/220 | 0 | 1.011× |
| RTX 3080 | 9.038 | 6.543 | 1.382× | 205/220 | 0 | 1.030× |
| RTX 4060 Ti | 8.766 | 5.472 | 1.602× | 636/660 | 12 | 0.972× |
| RTX 4070 Ti | 5.671 | 3.647 | 1.555× | 220/220 | 0 | 1.343× |
| RTX 5080 | 5.363 | 3.221 | 1.665× | 440/440 | 0 | 1.226× |
| RTX 5090 | 3.903 | 2.662 | 1.466× | 440/440 | 0 | 1.194× |
| All | 7.300 | 4.809 | 1.518× | 2315/2420 | 12 | 0.972× |

Controls, reported separately

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 2.270 | 1.676 | 1.354× | 95/96 | 0 | 1.038× |
| RTX 3070 | 2.064 | 1.708 | 1.209× | 92/96 | 0 | 1.042× |
| RTX 3080 | 1.972 | 1.745 | 1.130× | 82/96 | 0 | 1.031× |
| RTX 4060 Ti | 1.765 | 1.456 | 1.212× | 285/288 | 0 | 1.043× |
| RTX 4070 Ti | 1.513 | 1.335 | 1.133× | 86/96 | 0 | 1.032× |
| RTX 5080 | 1.574 | 1.591 | 0.989× | 22/192 | 95 | 0.926× |
| RTX 5090 | 1.521 | 1.540 | 0.988× | 0/192 | 54 | 0.926× |
| All | 1.739 | 1.550 | 1.123× | 662/1056 | 149 | 0.926× |

CUDA 12.8.93, isolated kernels from 09c65fda6, synthetic inputs. After warmup, each pair visits both arms in random order and again in reverse. Average the two CUDA event times per arm, then take the median ratio across pairs. The two time columns are separate geometric means of per-case medians in microseconds. The speedup column averages the paired ratios geometrically, weighting every GPU, shape and seed observation equally. Individual cases can fall below the aggregate. Timings are for warm graph replay.

A screening pass tried one, two, four and eight warps per CTA. Four warps preserved the original thread count and gave a consistent improvement across generations. Small calls on Blackwell were close to parity, so the existing short route remains. The change only targets expansion. It does not time the projection, GDN recurrence or layers around it.

Compiled the production CUDA unit for SM120a and syntax-checked the modified C++ test. Isolated kernel evidence only. No full CTest or model throughput claim.

## Reproduce

Run in this directory on Linux with nvcc and a single GPU. Replace 86 by 89 for Ada or 120a for Blackwell. Use the seed and pair count in each raw file.

```bash
bash run.sh 86 12471 11 > run-12471.csv
bash run.sh 86 13841 11 > run-13841.csv
bash run.sh 86 937 11 > run-937.csv
```

Case fields are heads, steps, value width, tokens and step-major flag. Raw files include only the operation under review. The harness can exercise additional operations. No model weights or network access are required. The cells file contains one summary per candidate per case, including controls and slow cases.
