# break NemoChonk prediction ties with one warp ballot

## Problem and scope

Mistral 5 Nano prefetch normally predicts six expert ids. The prediction kernel ranks sixteen candidates per lane, reduces the best score and then reduces the lowest matching id separately on every pick.

## Implementation

Assign consecutive ids to each lane via a shared row padded to 17 words. Use a balanced tournament with left priority inside each lane. After the warp score reduction, the first winning bit of a ballot identifies the owner. It writes the id and invalidates its local candidate. Equal scores, missing values and all-NaN rows retain the lower-id behavior. The large-expert fallback and the expert scores themselves do not change.

## Verification

For every pick compare all ids bit for bit to master, including tails and guard words. A double-precision sigmoid plus bias reference checks the selected score within 1e-6 on random rows. Separate exactly representable ties, infinities and all-NaN controls require the same index as the host. Sweep 64–512 experts, 1–1024 tokens, k = 1, 2, 6, 8 and 16. The repository test adds padding and tournament boundaries.

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 3.888 | 2.943 | 1.320× | 243/280 | 0 | 1.015× |
| RTX 3070 | 3.351 | 2.694 | 1.244× | 227/280 | 0 | 1.006× |
| RTX 3080 | 3.155 | 2.633 | 1.198× | 220/280 | 0 | 1.008× |
| RTX 4060 Ti | 2.718 | 2.211 | 1.229× | 214/280 | 0 | 1.000× |
| RTX 4070 Ti | 2.373 | 1.932 | 1.228× | 210/280 | 0 | 1.009× |
| RTX 5080 | 2.168 | 1.855 | 1.169× | 438/560 | 4 | 0.996× |
| RTX 5090 | 2.243 | 1.932 | 1.161× | 219/280 | 11 | 0.998× |
| All | 2.697 | 2.221 | 1.214× | 1771/2240 | 15 | 0.996× |

Controls, reported separately

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 3.469 | 2.794 | 1.241× | 18/20 | 0 | 1.016× |
| RTX 3070 | 3.516 | 2.831 | 1.242× | 18/20 | 0 | 1.023× |
| RTX 3080 | 3.604 | 2.925 | 1.232× | 18/20 | 0 | 1.022× |
| RTX 4060 Ti | 2.631 | 2.150 | 1.223× | 18/20 | 0 | 1.019× |
| RTX 4070 Ti | 2.575 | 2.101 | 1.225× | 18/20 | 0 | 1.020× |
| RTX 5080 | 2.587 | 2.021 | 1.280× | 37/40 | 0 | 1.000× |
| RTX 5090 | 2.989 | 2.351 | 1.272× | 19/20 | 0 | 1.000× |
| All | 2.964 | 2.372 | 1.249× | 146/160 | 0 | 1.000× |

CUDA 12.8.93, isolated kernels from 09c65fda6, synthetic inputs. After warmup, each pair visits both arms in random order and again in reverse. Average the two CUDA event times per arm, then take the median ratio across pairs. The two time columns are separate geometric means of per-case medians in microseconds. The speedup column averages the paired ratios geometrically, weighting every GPU, shape and seed observation equally. Individual cases can fall below the aggregate. Timings are for warm graph replay.

A sequential winner search was slower than the tree. The controls include tiny rows for which there is very little work to remove. Prefetch overlap and the cost of the following expert transfers are outside the measured interval.

The production CUDA translation unit compiled locally for SM89 and SM120a. The changed C++ tests passed a syntax check. Full linked CTest and serving throughput have not been measured.

## Reproduce

Run in this directory on Linux with nvcc and a single GPU. Replace 86 by 89 for Ada or 120a for Blackwell. Use the seed and pair count in each raw file.

```bash
bash run.sh 86 1193 9 > run-1193.csv
bash run.sh 86 6732 11 > run-6732.csv
```

Case = expert count, rows, requested ids, distribution (0 random, 1 ties and infinities, 2 all NaN). Raw files include only the operation under review. The harness can exercise additional operations. No model weights or network access are required. The cells file contains one summary per candidate per case, including controls and slow cases.
