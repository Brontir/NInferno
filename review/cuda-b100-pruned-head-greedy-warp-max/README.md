# Bounded head, greedy seed selection

Rebuild cells.csv with python3 verify.py. Extract each kit into its own empty directory.
Use bash run.sh 86 5 71318 for pilot, 86 11 71361 for final, 86 7 71369 for graph. Substitute 89 or 120a. CUDA 12.8.93 on Ampere/Ada, CUDA 13.4.59 on Blackwell. SM75 has a bar-only measurement outside the production domain. Data generated deterministically. Each ratio uses a paired mean of the forward and reverse runs before the median. Cold runs scrub 192 MiB, warm bar runs use six calls. Event quantization affects short latencies.

Arm 0 stock 1bf0bcb3b, arm 1 per-warp signed max. Pilot arms 2/3 first reduce a whole vector, with unrolling for 3. Arm 4 unrolls the current scan. Arm 5 combines 1 and 3. Only 1 is proposed.
Modes 0 greedy, 1 top 20, 2 top 64, 3 and 4 add filtering and softcap, mode 14 greedy with suppression and softcap. The graph uses 5 for this last case, with four BF16 warps and one rank. It calls the production kernels on 3, 4, 8 or 16 columns. It also zeroes the rest counters before each chain. Timing in microseconds.
