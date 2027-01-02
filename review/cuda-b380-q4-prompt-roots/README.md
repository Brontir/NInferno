## Path

The single-client prefill already knows both predecessors, the position base and the RoPE delta. Pass up to 768 IDs directly through the launch with the initial delta, destination slot and count. Build cache positions, optional RoPE positions and the two- or three-word window at the same time. The packet uses the three existing aligned allocations before embedding. Disk staging, interior captures, nonidentical token spans, multimodal calls and longer chunks retain the existing uploads. There is no new workspace region. The master version retains its host window for the tail. The overlay version composes with the pending resident expansion and uses its tail instead.

## Primary result on Qwen4-35B-A3B

The primary result covers the first admitted chunk of a plain text call, a pageable host span, trigrams and no rotary offset. Compare against the stronger pending resident expansion (#2971), including its first delta launch. Measure the input operations in isolation with IDs ready on the host. Exclude host context preparation, embedding, scratch binding and downstream reads on both sides. The launch's own packet construction is inside the timed interval.

| RTX 5090 | Before µs | After µs | Paired | Strict | ≥1.05× | Slower | Floor |
|---|---:|---:|---:|---:|---:|---:|---:|
| Primary | 9.906 | 2.717 | 3.648× | 3.643× | 52/52 | 0 | 3.407× |
| Seed 37011 | 12.441 | 3.353 | 3.710× | 3.706× | 26/26 | 0 | 3.432× |
| Seed 41421 | 7.887 | 2.202 | 3.588× | 3.580× | 26/26 | 0 | 3.407× |
| Control first-host2 | 10.022 | 2.750 | 3.648× | 3.642× | 52/52 | 0 | 3.369× |
| Control first-host2d | 12.524 | 2.726 | 4.598× | 4.590× | 52/52 | 0 | 4.213× |
| Control first-host3d | 12.546 | 2.738 | 4.584× | 4.578× | 52/52 | 0 | 4.234× |
| Control first-pin2 | 10.168 | 2.723 | 3.737× | 3.730× | 52/52 | 0 | 3.508× |
| Control first-pin2d | 12.695 | 2.721 | 4.670× | 4.660× | 52/52 | 0 | 4.326× |
| Control first-pin3 | 10.075 | 2.712 | 3.720× | 3.713× | 52/52 | 0 | 3.369× |
| Control first-pin3d | 12.799 | 2.750 | 4.658× | 4.648× | 52/52 | 0 | 4.355× |
| Control later-host2 | 7.455 | 2.745 | 2.718× | 2.713× | 52/52 | 0 | 2.513× |
| Control later-host2d | 10.044 | 2.744 | 3.663× | 3.658× | 52/52 | 0 | 3.400× |
| Control later-host3 | 7.408 | 2.718 | 2.727× | 2.721× | 52/52 | 0 | 2.511× |
| Control later-host3d | 9.966 | 2.716 | 3.668× | 3.664× | 52/52 | 0 | 3.411× |
| Control later-pin2 | 7.622 | 2.733 | 2.789× | 2.784× | 52/52 | 0 | 2.559× |
| Control later-pin2d | 10.196 | 2.723 | 3.749× | 3.742× | 52/52 | 0 | 3.434× |
| Control later-pin3 | 7.651 | 2.746 | 2.789× | 2.783× | 52/52 | 0 | 2.585× |
| Control later-pin3d | 10.289 | 2.757 | 3.734× | 3.727× | 52/52 | 0 | 3.471× |

Timings are per operation, on two distinct RTX 5090 hosts. Warmup precedes randomized
ABBA or BAAB pairs. The two sides of each pair are averaged per arm. Each cell reports
median times and the median paired ratio. Strict takes the smaller of the paired result
and the ratio of arm medians. Summaries are equal-weight geometric means of cells.
Counts and floors use the strict estimator. 60 repetitions per interval, eager stream events. The initial prototype timed 2.776× on zero-offset plain input versus the resident expansion. Its raw timings and sources are under screen/. The final version includes the initial delta publication on both sides.

## Correctness and limitations

Check all six output areas, the persistent device delta, and gaps against a CPU reference. Widths include 1, 2, 3 and both sides of each 32/128/512 boundary through 768. Exercise absent and restored predecessors. In-tree coverage includes a negative delta, independent host history and a guard word.

Later plain chunks are below 3× (2.721× in the matching host3 control). They never repeat the delta publication. The d suffix indicates nonzero offset, pin denotes pinned host memory and the number is the n-gram width. We do not assume any particular mix of prompts or offsets. Eager issue rates vary substantially between hosts.

The standalone comparison uses the dispatch at aeca5ceaa, with the prior 44 proposals
present while preparing the experiments. No full CTest or served throughput result
is claimed. Please check the complete model path before merging.

## Reproduction

CUDA 12.8 with nvcc and a C++20 host compiler. Run in this directory.



~~~bash
bash run.sh 120a 37011 9 > local-37011.csv
bash run.sh 120a 41421 11 > local-41421.csv
~~~
