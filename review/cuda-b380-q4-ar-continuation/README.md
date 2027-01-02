## Path

After the initial proposal the prefill and reuse-bridge loops copy a full BF16 carry and launch scalar position work at every step. On Qwen4 the stem consumes the previous carry before the final HC combine writes its destination. Reuse that storage and stage the cache and rotary coordinates in the spare target positions and IDs after word zero. Target verification has its own ingress. Leave the final cursor unchanged in value. Other families, single proposals and unsupported capacities use the original loop.

## Primary result on Qwen4-35B-A3B

Primary is the whole between-step handoff of a prefill proposal window. It includes the initial cursor, all rotary offsets, incremental cursor updates and copies of 8,192 BF16 words. The new implementation has a single positions launch and uses the existing carry in place. No MTP math is timed in this row. The additional carry control includes a synthetic consumer/producer on both sides and gives 3.77×. It is not a measurement of a whole draft step.

| RTX 5090 | Before µs | After µs | Paired | Strict | ≥1.05× | Slower | Floor |
|---|---:|---:|---:|---:|---:|---:|---:|
| Primary | 36.567 | 1.737 | 21.034× | 20.948× | 84/84 | 0 | 4.073× |
| Seed 19921 | 43.770 | 2.037 | 21.503× | 21.393× | 42/42 | 0 | 4.342× |
| Seed 17717 | 30.549 | 1.481 | 20.575× | 20.511× | 42/42 | 0 | 4.073× |
| Control carry | 46.747 | 12.365 | 3.783× | 3.768× | 84/84 | 0 | 2.562× |
| Control resident | 22.643 | 1.734 | 13.049× | 13.004× | 84/84 | 0 | 2.859× |

Timings are per operation, on two distinct RTX 5090 hosts. Warmup precedes randomized
ABBA or BAAB pairs. The two sides of each pair are averaged per arm. Each cell reports
median times and the median paired ratio. Strict takes the smaller of the paired result
and the ratio of arm medians. Summaries are equal-weight geometric means of cells.
Counts and floors use the strict estimator. 24 eager operations per CUDA-event interval. Depth is the total proposal count, including proposal zero. The stock handoff includes 1–14 full-state copies.

## Correctness and limitations

Test every draft extent from 2 through 15, deltas of 0, -71 and +31, nonzero origins, cursor and gap words. A recurrent GPU consumer of every prior word and both coordinates writes all 8,192 new words per step. Compare it to a sequential CPU oracle with explicit 16-bit wrapping. An in-tree position test checks the final cursor, separate axis arrays and sentinels. The resident control removes all old carry copies and compares position management alone.

This affects the first set of proposals following prompt processing only. In decode the existing batched speculative round is unaffected. Host dispatch costs vary between machines and depth has a large effect. The largest ratios result from removing work; do not extrapolate them to logits, attention, the MTP block or request speed.

The standalone comparison uses the dispatch at aeca5ceaa, with the prior 44 proposals
present while preparing the experiments. No full CTest or served throughput result
is claimed. Please check the complete model path before merging.

## Reproduction

CUDA 12.8 with nvcc and a C++20 host compiler. Run in this directory.



~~~bash
bash run.sh 120a 19921 9 > local-19921.csv
bash run.sh 120a 17717 11 > local-17717.csv
~~~
