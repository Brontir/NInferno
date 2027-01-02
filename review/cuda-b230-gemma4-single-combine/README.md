# Keep the first gemma 4 split combine in a single warp

Base 81784a18b6d77000548888f20103f237a53e0a9a. Cuda compilation tools, release 12.8, V12.8.93.

The columns width, batch, heads and arg identify tokens per row, number of rows, query heads and split capacity. kind is 16 times the channel count plus eight for sinks and a position case (0/1 in the screen and 2/3 on confirmation). The screen uses 32-key tiles. Confirmation uses 16 for 512 channels and for 256 channels with 32 query heads, 32 otherwise. Form selection is a direct call to gemma4_combine_form and gemma4_combine_for using the supplied budget. arg > 8 marks unchanged controls in the confirmation. The screen executable contains two rejected experiments on larger forms to retain random draws. No changes to those forms are included.

Compare every BF16 output byte against the parent form, check the output guard, and independently reconstruct all normalized components with FP64 exponentials and sums. Inactive split tails contain NaNs. Cases include negative-infinity maxima, sinks, windowed and global contexts, padded positions and multiple batch rows. The confirmation adds a different input seed, tile sizes and geometries, including unchanged nine- and sixteen-slot controls. Each trial selects the production combine form for a supplied split budget. It does not time the planner or imply each device would request every budget. The PDL attribute is enabled on supported GPUs with no overlapping producer or projection. Follow-up risk is the large batch near the occupancy boundary. Inspect the raw tail cases on RTX 3060 before changing the planner.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The SM89 object compiled locally from the updated CUDA test translation unit, including the production header. The full engine test was not linked or run.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only r2 rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash screen.sh 89 > screen.csv
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| screen | RTX 3070 | 192 | 2.2720 | 1.8517 | 1.200x | 190 | 0 | 1.008x |
| screen | RTX 4090 | 192 | 1.8560 | 1.7280 | 1.076x | 153 | 1 | 0.998x |
| screen | RTX 5070 Ti | 192 | 2.7207 | 2.1200 | 1.243x | 187 | 1 | 0.998x |
| screen | RTX 5090 | 192 | 1.1360 | 0.9970 | 1.146x | 172 | 0 | 1.001x |
| confirm-R1 | RTX 3080 | 592 | 2.0907 | 1.8750 | 1.135x | 588 | 2 | 0.991x |
| confirm-R1 | RTX 4060 Ti | 592 | 1.7707 | 1.5533 | 1.157x | 585 | 0 | 1.019x |
| confirm-R1 | RTX 5080 | 592 | 1.2660 | 1.0920 | 1.184x | 565 | 1 | 0.972x |
| confirm-R2 | RTX 3060 | 592 | 2.4320 | 2.0243 | 1.187x | 558 | 10 | 0.960x |
| confirm-R2 | RTX 5070 Ti | 592 | 2.6393 | 2.0377 | 1.216x | 577 | 0 | 1.004x |

Of 3728 target cases, 3575 gained at least 5% and 15 measured slower. The worst paired ratio was 0.960x. The 720 control cases reached 1.000x overall with 261 slower, worst 0.980x.

- screen-RTX_3070 device=NVIDIA GeForce RTX 3070, cc=86, sms=46, seed=571635, samples=7
- screen-RTX_4090 device=NVIDIA GeForce RTX 4090, cc=89, sms=128, seed=571635, samples=7
- screen-RTX_5070_Ti device=NVIDIA GeForce RTX 5070 Ti, cc=120, sms=70, seed=571635, samples=7
- screen-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=571635, samples=7
- confirm-R1-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=715082, samples=9
- confirm-R1-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=715082, samples=9
- confirm-R1-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=715082, samples=9
- confirm-R2-RTX_3060 device=NVIDIA GeForce RTX 3060, cc=86, sms=28, seed=715082, samples=9
- confirm-R2-RTX_5070_Ti device=NVIDIA GeForce RTX 5070 Ti, cc=120, sms=70, seed=715082, samples=9
