## Recheck of #2430 at native SM120 linkage

Replayed the [original proof](../cuda-b50-iq2-gate-r8-native/README.md) with the same iq2c.tgz and seed 75173 instead of 75242. Same pinned Qwen4 35B layer 0 and 24 banks, synthetic activation and routing inputs. Includes random spread through 256 experts, a set of 48, and the same eight. Eleven mirrored trials. Time columns give geometric means of the cell medians for the original A and unrestricted P. Speedups compare the per-cell paired medians against A and the stronger of A and B. Losses are relative to A.

| RTX | T | Cells | A → P µs | vs A | vs stronger | Losses | Worst vs A |
|---|---|---:|---:|---:|---:|---:|---:|
| 5060 Ti | 2 | 9 | 24.400 → 23.121 | 1.0560× | 1.0071× | 2 | 0.9762× |
| 5060 Ti | 3–4 | 18 | 36.995 → 36.329 | 1.0185× | 0.9634× | 11 | 0.9320× |
| 5080 | 2 | 9 | 13.235 → 12.177 | 1.0875× | 1.0328× | 0 | 1.0449× |
| 5080 | 3–4 | 18 | 19.194 → 18.090 | 1.0605× | 1.0099× | 7 | 0.9591× |
| 5090 | 2 | 9 | 8.850 → 7.734 | 1.1440× | 1.0939× | 0 | 1.0607× |
| 5090 | 3–4 | 18 | 11.770 → 10.711 | 1.0984× | 1.0563× | 0 | 1.0079× |

Hot repetitions pull up the mean while wider spreads can regress. Restrict the added dispatch to SM8x where the grouped kernel gains held up. This gives up wins on 5090. Keep all other two-scale dispatch unchanged, including two slots on SM120. These replays price the rejected specialization before the guard.

~~~sh
python3 verify.py >reproduced.csv
diff -u cells.csv reproduced.csv
mkdir rerun
tar -xzf kits/iq2c.tgz -C rerun
(cd rerun && bash run.sh 120a 11 75173 >run.csv 2>test.log)
~~~
