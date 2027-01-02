## Path

On a private endpoint, a stable shared prefix or a restored checkpoint, the MTP reuse bridge consumes exactly one column. The plan selects BeforeSuffix or AfterExactHit. Submit cache position, three rotary coordinates, one committed column and the destination slot together. The original host triple can expire after the call. Keep the existing paths for other families and device-only callers. The slot is still the destination selected on the text card. The forwarded host view is explicitly restricted to three axes and one column.

## Primary result on Qwen4-35B-A3B

This measures the entire six-word handoff, not MTP arithmetic. Both pageable and pinned host triples are included in equal numbers. Baseline is three scalar launches plus an asynchronous three-int upload; candidate is a by-value launch. Neither side includes unrelated hidden state, projections, allocation or sampling.

| RTX 5090 | Before µs | After µs | Paired | Strict | ≥1.05× | Slower | Floor |
|---|---:|---:|---:|---:|---:|---:|---:|
| Primary | 4.520 | 1.136 | 3.980× | 3.974× | 80/80 | 0 | 3.812× |
| Seed 6791 | 4.138 | 1.026 | 4.034× | 4.030× | 40/40 | 0 | 3.887× |
| Seed 20087 | 4.937 | 1.258 | 3.926× | 3.919× | 40/40 | 0 | 3.812× |
| Control one-host | 3.281 | 1.136 | 2.888× | 2.884× | 40/40 | 0 | 2.773× |
| Control one-pin | 4.090 | 1.134 | 3.604× | 3.600× | 40/40 | 0 | 3.248× |

Timings are per operation, on two distinct RTX 5090 hosts. Warmup precedes randomized
ABBA or BAAB pairs. The two sides of each pair are averaged per arm. Each cell reports
median times and the median paired ratio. Strict takes the smaller of the paired result
and the ratio of arm medians. Summaries are equal-weight geometric means of cells.
Counts and floors use the strict estimator. 72 calls per interval in a stream, timed using CUDA events. Controls prefixed one- use the resident count.

## Correctness and limitations

Twenty independent triples per host and allocation mode, alternating identical axes with independent axes. A host reference checks all outputs and guard words after each implementation. A focused in-tree regression exercises the packet with unequal axes, a nonzero slot and destination gaps.

The exact number of microseconds depends on host launch rates. A separate hypothetical control reuses a resident one so only two stock scalar launches remain. The pageable version of that control is below 3×. This handoff is paid at prefix reuse and is absent on a root prompt and ordinary decode.

The standalone comparison uses the dispatch at aeca5ceaa, with the prior 44 proposals
present while preparing the experiments. No full CTest or served throughput result
is claimed. Please check the complete model path before merging.

## Reproduction

CUDA 12.8 with nvcc and a C++20 host compiler. Run in this directory.



~~~bash
bash run.sh 120a 6791 9 > local-6791.csv
bash run.sh 120a 20087 11 > local-20087.csv
~~~
