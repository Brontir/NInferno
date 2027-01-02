## Path

For an unsplit trunk prompt the caller already knows the final two IDs. Pass them by
value to the state store. The first block writes both the working copies and the
checkpoint. Other layers continue to write their own QSA keys and positions.
Checkpointed prefill, MTP and bulk state commits keep their earlier behavior.

## Secondary result on Qwen4-35B-A3B

Single Qwen4-35B-A3B continuation. All ten trunk layers with a separate MTP layer.
One and three position axes, random IDs and a missing predecessor. The actual
pageable two-word upload and the complete state store are timed eagerly with
CUDA events across 60 submissions. Pinned input is a separate control.

| RTX 5090 | Before µs | After µs | Paired | Strict | ≥1.05× | Slower | Floor |
|---|---:|---:|---:|---:|---:|---:|---:|
| Primary | 3.807 | 1.913 | 1.999× | 1.982× | 48/48 | 0 | 1.835× |
| Seed 8071 | 2.696 | 1.327 | 2.029× | 2.027× | 24/24 | 0 | 1.993× |
| Seed 30343 | 5.375 | 2.755 | 1.970× | 1.938× | 24/24 | 0 | 1.835× |
| Control pinned | 4.755 | 1.899 | 2.501× | 2.492× | 48/48 | 0 | 1.893× |

Timings are per operation, on two distinct RTX 5090 hosts. Warmup precedes randomized
ABBA or BAAB pairs. The two sides of each pair are averaged per arm. Each cell reports
median times and the median paired ratio. Strict takes the smaller of the paired result
and the ratio of arm medians. Summaries are equal-weight geometric means of cells.
Counts and floors use the strict estimator. 

## Correctness and limitations

The CPU oracle reconstructs the whole state plane, token storage, positions and
keys, including the reserved tail layer and neighboring slots. The test in the
tree checks both representations of the two token IDs after one store.

Generated state, no host-to-device weight copy. Performance depends on host
submission and the stream's preceding work. The initial runs use eight pairs
per cell, the confirmation thirteen.

The standalone comparison uses the dispatch at aeca5ceaa, with the prior 44 proposals
present while preparing the experiments. No full CTest or served throughput result
is claimed. Please check the complete model path before merging.

## Reproduction

CUDA 12.8 with nvcc and a C++20 host compiler. Run in this directory.



~~~bash
bash run.sh 120a 8071 8 > local-8071.csv
bash run.sh 120a 30343 13 > local-30343.csv
~~~
