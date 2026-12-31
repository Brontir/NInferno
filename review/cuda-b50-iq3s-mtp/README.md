## Qwen3.6 MTP follow-up with the same IQ3_S kernel

This follows the review of #2428 and #2431. The MTP upload at [5bc3e238](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/tree/5bc3e238d916f48a861bac2f8a1990a0e9b7e98d) differs from the plain upload. The UD-IQ3_XXS tensor table has **37 IQ3_S Down banks**, three IQ4_XS and one Q3_K. This test pins all 256 experts from **block 16** of the MTP file. Generated activations, top-eight assignments, K=512, 2048 output rows. No production code change.

| GPU | T=2048 A → E µs | T=4096 A → E µs | T=36864 A → E µs | GM vs best, T≥2048 |
|---|---:|---:|---:|---:|
| 3090 | 862.18 → 775.98 | 1506.73 → 1333.05 | 11511 → 10085 | 1.134× |
| 4080 SUPER | 567.33 → 511.00 | 989.44 → 853.50 | 7766 → 6435 | 1.155× |
| 4090 | 420.09 → 346.88 | 762.14 → 582.38 | 6352 → 4436 | 1.316× |
| 5070 Ti | 1354.38 → 1099.30 | 2364.58 → 1819.55 | 19537 → 13507 | 1.306× |
| 5090 | 309.58 → 250.62 | 570.03 → 438.96 | 4611 → 3374 | 1.295× |

Times are medians with skewed routing. The GM column includes nine cells per GPU across three distributions. Each trial includes both ABBA and BAAB with a warm event before each order. Nine trials per cell per arm, with a new seed. Compare to the maximum paired gain of the shipped 64-slot launch, opposite lookahead and five separately replanned 32/16-slot launches.

- **45/45 at T≥2048 above 5% vs best**, geometric mean 1.2385×, minimum 1.1115×.
- All lengths, starting with T=1025, **70/70 above 5% vs deployed**. Relative to the full control set the mean drops to 1.1376×. Only 51/70 clear 5% and 13 are slower, worst 0.778×. This reproduces the short-width problem on a second model.
- 1,120 full output comparisons including two extra bias layouts. All passed. Timings are isolated launches. T=36864 is a single direct stress call. The actual chunk limit determines what the server uses. The 13% trace on another run cannot establish an end-to-end gain here.

## Replay

Python 3.10+ suffices for the offline check. From this directory use `python3 verify.py --check`. The kit contains a public range fetcher and checksums, no weight data. Under Linux with CUDA 12.8 and Python 3, unpack `kits/mtp.tgz` in an empty directory and run `bash run.sh 89 9 99271 >run.csv 2>test.log` there. Use 86 for 3090 or 120a for the tested Blackwell devices. The original Qwen4 archive documents the arms and kernel comparison. A timing row records the average of each corresponding pair of events across the two orders. The warmer is excluded from all four event columns.
