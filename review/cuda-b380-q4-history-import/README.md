## Path

Joint prefill can bring in several forked sequence states. Each 320 KiB slot
includes a working-history image. Read the token pair and QSA tails from the
original slot at the same time as the convolution planes are copied.
Check for dependencies and duplicate outputs before using the parallel path.
Unchanged rows and a common read-only ancestor are safe. Ordered moves remain
available when a source may also be another row's destination.

## Primary result on Qwen4-35B-A3B

Measured the complete eager group of device transfers plus ten-layer state
load with generated Qwen4 layouts. Two through eight clients, shared or
independent sources and mixtures with unchanged slots. The control forces
the new implementation for a single move. Production requires two changes.
CUDA events cover 60 calls. Eight pairs in the first run, thirteen in confirmation.

| RTX 5090 | Before µs | After µs | Paired | Strict | ≥1.05× | Slower | Floor |
|---|---:|---:|---:|---:|---:|---:|---:|
| Primary | 11.653 | 2.287 | 5.098× | 5.091× | 40/40 | 0 | 2.822× |
| Seed 8071 | 7.972 | 1.784 | 4.469× | 4.466× | 20/20 | 0 | 2.822× |
| Seed 30343 | 17.034 | 2.931 | 5.816× | 5.804× | 20/20 | 0 | 3.407× |
| Control control | 4.359 | 2.066 | 2.115× | 2.106× | 8/8 | 0 | 1.887× |

Timings are per operation, on two distinct RTX 5090 hosts. Warmup precedes randomized
ABBA or BAAB pairs. The two sides of each pair are averaged per arm. Each cell reports
median times and the median paired ratio. Strict takes the smaller of the paired result
and the ratio of arm medians. Summaries are equal-weight geometric means of cells.
Counts and floors use the strict estimator. 

## Correctness and limitations

An independent CPU replay checks the complete slot planes, token pairs and
all key and position buffers including unselected rows and an untouched MTP
layer. A focused state test exercises two destinations of a single source.

This needs concurrent forked states in a joint prompt. It will not speed up
ordinary calls on existing in-place sessions. Inputs and choice of participating
clients are fixed before timing. The new arm includes descriptor packing and
dependency checks, the common construction of the slot ID tensor is excluded.

The standalone comparison uses the dispatch at aeca5ceaa, with the prior 44 proposals
present while preparing the experiments. No full CTest or served throughput result
is claimed. Please check the complete model path before merging.

## Reproduction

CUDA 12.8 with nvcc and a C++20 host compiler. Run in this directory.



~~~bash
bash run.sh 120a 8071 8 > local-8071.csv
bash run.sh 120a 30343 13 > local-30343.csv
~~~
