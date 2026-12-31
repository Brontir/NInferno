## Q4_K Down, native SM120 confirmation for #2436

Only the linkage setting and its checksum change from the [q4proof kit](../cuda-b50-wide-down/README.md). CUDA 12.8.93, -rdc=false for the native target. Generated activations and routing. Each GPU used its own pinned weight fetch and check. These are isolated GPU timings. Time columns give geometric means of per-cell medians. Relative speedups use paired ratios against the strongest named control in each cell. Losses and the five percent threshold refer to that control. Raw timing rows include the alternative arms and additional checks.

E, real Qwen4 banks for both decoders and T≥2048, against the original A/B/W/V/P/Q/R envelope. F is the other new implementation. The 30 shorter prompts gave 1.0620× with nine losses, worst 0.8819×.

| RTX | Cases | A → proposed µs | vs strongest | ≥5% | Losses | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| 5070 Ti | 16 | 876.118 → 685.611 | 1.2675× | 16 | 0 | 1.1619× |
| 5080 | 16 | 682.650 → 560.428 | 1.2104× | 16 | 0 | 1.1301× |
| 5090 | 16 | 416.552 → 314.909 | 1.3154× | 16 | 0 | 1.2079× |
| All | 48 | 629.231 → 494.608 | 1.2637× | 48 | 0 | 1.1301× |

### Reproduction

Run the offline comparison first. The last three commands repeat the experiment on Linux with a compatible CUDA GPU and network access to the pinned public weight ranges.

~~~sh
python3 verify.py >recomputed.csv
diff -u cells.csv recomputed.csv
mkdir replay
tar xzf kits/q4proof.tgz -C replay
(cd replay && bash run.sh 120a 9 62073 >run.csv 2>test.log)
~~~
