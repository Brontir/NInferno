## IQ4_NL Down, native SM120 confirmation for #2421

Only the linkage setting and its checksum change from the [proof kit](../cuda-b50-iq4nl-down/README.md). CUDA 12.8.93, -rdc=false for the native target. Generated activations and routing. Each GPU used its own pinned weight fetch and check. These are isolated GPU timings. Time columns give geometric means of per-cell medians. Relative speedups use paired ratios against the strongest named control in each cell. Losses and the five percent threshold refer to that control. Raw timing rows include the alternative arms and additional checks.

B, primary=1, spread on all three real banks. Stronger of A and W. U is a separate preload experiment. Adding U to this envelope leaves 1.0841× with 47/117 at least 5% faster, 14 losses, worst 0.9073×. Against A there was one loss among all 540 cases including synthetic inputs, warm Inkling T=8 on 5090, 0.9808×.

| RTX | Cases | A → proposed µs | vs strongest | ≥5% | Losses | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| 5070 Ti | 39 | 97.379 → 70.721 | 1.3764× | 39 | 0 | 1.2583× |
| 5080 | 39 | 86.548 → 64.761 | 1.3362× | 39 | 0 | 1.2309× |
| 5090 | 39 | 47.182 → 37.911 | 1.2447× | 39 | 0 | 1.1814× |
| All | 117 | 73.536 → 55.788 | 1.3179× | 117 | 0 | 1.1814× |

### Reproduction

Run the offline comparison first. The last three commands repeat the experiment on Linux with a compatible CUDA GPU and network access to the pinned public weight ranges.

~~~sh
python3 verify.py >recomputed.csv
diff -u cells.csv recomputed.csv
mkdir replay
tar xzf kits/proof.tgz -C replay
(cd replay && bash run.sh 120a 9 89154 >run.csv 2>test.log)
~~~
