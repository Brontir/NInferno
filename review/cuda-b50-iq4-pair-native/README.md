## IQ4_NL Down, paired stores, native SM120 confirmation for #2436

Only the linkage setting and its checksum change from the [proof kit](../cuda-b50-iq4-pair/README.md). CUDA 12.8.93, -rdc=false for the native target. Generated activations and routing. Each GPU used its own pinned weight fetch and check. These are isolated GPU timings. Time columns give geometric means of per-cell medians. Relative speedups use paired ratios against the strongest named control in each cell. Losses and the five percent threshold refer to that control. Raw timing rows include the alternative arms and additional checks.

E, all 36 real-weight cases per GPU against the best of A/B/P/W. Against A alone 108/108 improve with a minimum 1.0171×.

| RTX | Cases | A → proposed µs | vs strongest | ≥5% | Losses | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| 5070 Ti | 36 | 1067.999 → 986.909 | 1.0759× | 23 | 3 | 0.9763× |
| 5080 | 36 | 868.037 → 807.507 | 1.0688× | 26 | 2 | 0.9808× |
| 5090 | 36 | 490.936 → 448.594 | 1.0888× | 22 | 2 | 0.9779× |
| All | 108 | 769.209 → 709.728 | 1.0778× | 71 | 7 | 0.9763× |

### Reproduction

Run the offline comparison first. The last three commands repeat the experiment on Linux with a compatible CUDA GPU and network access to the pinned public weight ranges.

~~~sh
python3 verify.py >recomputed.csv
diff -u cells.csv recomputed.csv
mkdir replay
tar xzf kits/proof.tgz -C replay
(cd replay && bash run.sh 120a 9 49531 >run.csv 2>test.log)
~~~
