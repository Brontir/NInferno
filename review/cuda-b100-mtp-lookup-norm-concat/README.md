# Normalize two projection inputs without materializing a gathered row

Run `python3 -B verify.py > rebuilt.csv` in this directory and compare it with cells.csv. On Linux, extract each kit to a fresh directory, e.g. for merge run `bash run.sh 89 11 85523 > run.csv 2> test.log`. Use the real target from the logs (75, 86, 89 with CUDA 12.8 or 120a with 13.4). Each archive checks its sources before compilation. Measured CUDA graph device times, in microseconds per join. These are generated fixtures for the device operation. No model files or served throughput measurements.

The code of the control and the tested device function come from a3dc94646 and the proposal respectively. The subsequent b27038d0a change did not touch those operations. Controls use the deployed dense vector gather or split Q6/Q8 quartet gather followed by the two-plane RMSNorm concat. The 5120 pilot respects the dedicated Q8 gather. The candidate must preserve the initial BF16 rounding of the gathered words, independent gain vectors and the original lane reduction order.

## Protocol

Compare the input to its saved copy and the entire packed output with guard words against the control. Additional tests include arbitrary BF16 and half bit patterns, repeated IDs and the edge of the table. The log counts executions including the control. Timed fixtures use ordinary signed magnitudes. Within a trial average forward and reverse times from a shuffled order and its reversal, then take the median of paired ratios over trials. before_us and after_us are separate medians.

- cold=0 replays the same IDs in a graph of 20 operations.
- cold=1 touches 192 MiB before the event, then times one operation. This is a pressure test with coarse event granularity on some cards. It does not ensure every cache line is cold.
- cold=2 changes the ID vector on every one of 20 operations. Other operands stay at fixed addresses. The final output of the graph is checked.
- cold=3 adds a read of only the IDs after pressure, outside the interval.

## Kits

- join (7, 85417), arms 1 direct pair, 2 shared quartets, 3 direct pair with a repeated final warp reduction.
- quad (9, 85441), add arms 4 and 5 for 128 threads and two parallel sums with a 16-lane tree, 6 for the shared layout plus a final warp reduction in each warp. These two pilots time four widths and T = 1,3,8,16. The 5120 result was weak, especially on SM120. Keep it on the current ten-pass implementation.
- merge (11, 85523), arm 1 is the proposed kernel over all eight six-pass widths with T = 1,2,3,4,8,16. Codes 6, 8 and 16 denote RowSplit Q6 G64, RowSplit Q8 G32 and dense BF16. Each board has 432 cells. Use only this kit for the main results.
- pref (9, 85555), arm 1 is the proposed kernel, arm 2 instead loads the gain before staging. Four widths, all six token counts and all four cache tests. Two independent runs include a repeated 5080, kept as separate series. The extra prefetch did not help overall.
