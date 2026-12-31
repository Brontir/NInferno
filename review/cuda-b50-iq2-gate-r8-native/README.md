## IQ2 R8 GateUp, native SM120 confirmation for #2430

Only the linkage setting and its checksum change from the [iq2c kit](../cuda-b50-iq2-gate-r8/README.md). CUDA 12.8.93, -rdc=false for the native target. Generated activations and routing. Each GPU used its own pinned weight fetch and check. These are isolated GPU timings. Time columns give geometric means of per-cell medians. Relative speedups use paired ratios against the strongest named control in each cell. Losses and the five percent threshold refer to that control. Raw timing rows include the alternative arms and additional checks.

P, real=1, T=2–4 including skew, scatter and hot inputs. Compare the paired speedup of P to max(1, speedup of B) on the same input. Against A alone there were 17 losses in 81 cells, all T3–4. T2 gained 1.1008× vs A and 1.0523× vs best without losses. Do not extrapolate the original Ampere results to T3–4 on these GPUs.

| RTX | Cases | A → proposed µs | vs strongest | ≥5% | Losses | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| 5070 Ti | 27 | 18.969 → 17.554 | 1.0217× | 9 | 12 | 0.9018× |
| 5080 | 27 | 16.273 → 15.305 | 1.0137× | 6 | 10 | 0.9253× |
| 5090 | 27 | 10.652 → 9.651 | 1.0606× | 17 | 3 | 0.9806× |
| All | 81 | 14.870 → 13.738 | 1.0318× | 32 | 25 | 0.9018× |

### Reproduction

Run the offline comparison first. The last three commands repeat the experiment on Linux with a compatible CUDA GPU and network access to the pinned public weight ranges.

~~~sh
python3 verify.py >recomputed.csv
diff -u cells.csv recomputed.csv
mkdir replay
tar xzf kits/iq2c.tgz -C replay
(cd replay && bash run.sh 120a 11 75242 >run.csv 2>test.log)
~~~
