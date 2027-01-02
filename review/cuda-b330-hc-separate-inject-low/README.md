# Share the Flash-Next low activation across short HC inject dots

## Problem and scope

Qwen3.8 Flash-Next uses a rank-320 hyper-connection with separate FP32 inject rows. A short unfused mix sends the low activation and the four independent dot products to separate kernels before Up.

## Implementation

Place one stripe of the low SiLU along each inject row. The range is rounded to a warp. Each work item has a unique writer, with the original 512-lane dot, FMA order, final warp sum and PDL calls. The new launch requires separate inject, rank up to 512, flattened width at least 8192, up to 16 columns and at most one block per SM in the grid. All other cases keep the original sequence.

## Verification

Validate the low BF16 values and FP32 dots against an independent double precision reference for every element, then compare the two complete output buffers and tails byte-for-byte against the two stock launches. Enable dependent launch attributes on SM90 and above.

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3080 | 3.594 | 2.678 | 1.342× | 144/144 | 0 | 1.222× |
| RTX 4060 Ti | 2.715 | 1.983 | 1.369× | 72/72 | 0 | 1.268× |
| RTX 5080 | 2.210 | 1.742 | 1.268× | 143/144 | 0 | 1.032× |
| RTX 5090 | 2.095 | 1.598 | 1.311× | 144/144 | 0 | 1.152× |
| All | 2.576 | 1.958 | 1.316× | 503/504 | 0 | 1.032× |

Cases are hidden width 2048, 2560 or 3072, token count, rank 256, 320 or 512 and SM count. Measure both launches against the fused one. Adjacent downstream projection, upstream normalization and their overlap are outside the timed interval. The low and normalized inputs are separate device arrays.

CUDA 12.8.93. Isolated operators from `016320005cffdffbe23c87a0277f0f85c59404f3` on generated data. After warmup, each sample shuffles the arms and repeats them in reverse order. CUDA events bracket graph replay. Average the two observations per arm, then take the median of paired ratios within each case. The two time columns are geometric means of the individual medians, in microseconds. The speedup is a separate geometric mean of the paired ratios with equal weight per case. The confirmation uses seed 109811 and 13 pairs. The lowest primary ratio is on RTX 5080 at `3072-14-256-84`.

The original one-wave hypothesis gave 3.959 to 3.010 µs, 1.315×, 760/774 at 1.05× or better, 10 slower, minimum 0.857×. On Blackwell some medium calls had a slower tail within one wave. For the proposed decode and verification interval I selected the additional limit of 16 columns after that sweep. I then repeated every column count 1–44 with seed 109811 and 13 pairs, on a separate set of instances. That is the primary table above. This patch is a narrower revision of the initial proposal. The entire previous screen and wider forced interval remain in the kit.

In the first one-wave sweep before that restriction, the 5090 lost at 28 and 36 columns. The proposed short scope on all nine cards from that sweep gave 3.708 to 2.794 µs, 1.327×, 718/720 at 1.05× or better, 0 slower, minimum 1.030×. The independent repeat of three GPUs in job 17 gave 2.791 to 2.116 µs, 1.319×, 359/360 at 1.05× or better, 0 slower, minimum 1.047×. In the initial Flash-Next screen I also tried placing the activation at the end of the FFMA loop and unrolling the dot. For up to one wave, the initial early version gave 2.636 to 1.994 µs, 1.322×, 16/16 at 1.05× or better, 0 slower, minimum 1.203×. The late version unrolled by two gave 2.636 to 2.566 µs, 1.028×, 9/16 at 1.05× or better, 6 slower, minimum 0.844×.

Outside the primary interval, 4.325 to 3.719 µs, 1.163×, 948/1080 at 1.05× or better, 63 slower, minimum 0.826×.

Compiled the production CUDA unit for SM120a and syntax-checked the modified C++ test with MSVC. No full CTest or model throughput claim.

## Replay

Run from this directory on a machine with CUDA 12.8.1 and Python 3. Use 75 on Turing, 86 on Ampere, 89 on Ada or 120a on Blackwell. `ij2` is the confirmation. The other folders contain screening attempts. A harness aborts if validation fails. Files in `raw` contain paired times for each tested GPU. The `included` column of `cells.csv` marks the primary observations. Job 20 in ij2 is the primary confirmation. Job 17 contains the earlier partial run with the same seed. The two use the same commands.

~~~bash
sm=86
( cd inj && bash run.sh "$sm" 2821 7 > replay.csv )
( cd ij1 && bash run.sh "$sm" 63118 11 > replay.csv )
( cd ij2 && bash run.sh "$sm" 109811 13 > replay.csv )
~~~
