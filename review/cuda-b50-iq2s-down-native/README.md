## IQ2_S Down, native SM120 confirmation for #2428

Only the linkage setting and its checksum change from the [proof kit](../cuda-b50-iq2s-down/README.md). CUDA 12.8.93, -rdc=false for the native target. Generated activations and routing. Each GPU used its own pinned weight fetch and check. These are isolated GPU timings. Time columns give geometric means of per-cell medians. Relative speedups use paired ratios against the strongest named control in each cell. Losses and the five percent threshold refer to that control. Raw timing rows include the alternative arms and additional checks.

B with both held-out real Qwen4 banks, including balanced, uniform, spread and long. Use vs_best from the frozen verifier.

| RTX | Cases | A → proposed µs | vs strongest | ≥5% | Losses | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| 5070 Ti | 31 | 1044.022 → 732.167 | 1.3553× | 31 | 0 | 1.2238× |
| 5080 | 31 | 866.657 → 626.594 | 1.3197× | 31 | 0 | 1.2100× |
| 5090 | 31 | 457.383 → 351.306 | 1.2479× | 31 | 0 | 1.0822× |
| All | 93 | 745.211 → 544.203 | 1.3069× | 93 | 0 | 1.0822× |

### Reproduction

Run the offline comparison first. The last three commands repeat the experiment on Linux with a compatible CUDA GPU and network access to the pinned public weight ranges.

~~~sh
python3 verify.py >recomputed.csv
diff -u cells.csv recomputed.csv
mkdir replay
tar xzf kits/proof.tgz -C replay
(cd replay && bash run.sh 120a 7 28471 >run.csv 2>test.log)
~~~
