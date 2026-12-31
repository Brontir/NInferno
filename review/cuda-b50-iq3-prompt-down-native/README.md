## IQ3_XXS Down, native SM120 confirmation for #2428

Only the linkage setting and its checksum change from the [proof kit](../cuda-b50-iq3-prompt-down/README.md). CUDA 12.8.93, -rdc=false for the native target. Generated activations and routing. Each GPU used its own pinned weight fetch and check. These are isolated GPU timings. Time columns give geometric means of per-cell medians. Relative speedups use paired ratios against the strongest named control in each cell. Losses and the five percent threshold refer to that control. Raw timing rows include the alternative arms and additional checks.

G, K=512 on the real proof bank, against the best of A, B, C and O. K=256/768 in the raw file are remapped shape checks. The independent leg medians can give slightly different speedups.

| RTX | Cases | A → proposed µs | vs strongest | ≥5% | Losses | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| 5070 Ti | 33 | 719.674 → 565.849 | 1.1885× | 33 | 0 | 1.1461× |
| 5080 | 33 | 615.902 → 486.574 | 1.1908× | 33 | 0 | 1.1273× |
| 5090 | 33 | 328.512 → 272.501 | 1.1486× | 30 | 0 | 1.0167× |
| All | 99 | 526.098 → 421.767 | 1.1759× | 96 | 0 | 1.0167× |

### Reproduction

Run the offline comparison first. The last three commands repeat the experiment on Linux with a compatible CUDA GPU and network access to the pinned public weight ranges.

~~~sh
python3 verify.py >recomputed.csv
diff -u cells.csv recomputed.csv
mkdir replay
tar xzf kits/proof.tgz -C replay
(cd replay && bash run.sh 120a 9 84341 >run.csv 2>test.log)
~~~
