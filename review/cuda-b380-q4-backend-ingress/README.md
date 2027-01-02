## Path

The Qwen4 joint prompt path launches shifted prompt transfers, generated-token
copies and independent backend table row uploads for each client. Pass the few
boundary tokens and table indices by value. Shift interior tokens from the live
packed device IDs. Reuse the private head scratch after its last read. A row with
one token has no interior, and only finishing rows consume compact sample indices.
The per-row MTP calls, KV placement and ordering do not change. The single-row
and non-Qwen4 paths keep the original sequence.

## Primary result on Qwen4-35B-A3B

Full group of input submissions and GPU completion, including the host packing
loop. CUDA events span 36 eager repetitions. Main grid uses ordinary host vectors.
Pinned sources are a control. Two to eight clients, randomized lengths up to 512
per row, all finishing, all partial or alternating. Measurements use generated IDs.
This is the separate backend-row path, not the Nemotron prompt assembler in #2975.

| RTX 5090 | Before µs | After µs | Paired | Strict | ≥1.05× | Slower | Floor |
|---|---:|---:|---:|---:|---:|---:|---:|
| Primary | 19.787 | 2.056 | 9.624× | 9.610× | 252/252 | 0 | 3.002× |
| Seed 7311 | 30.125 | 3.005 | 10.022× | 10.010× | 126/126 | 0 | 3.329× |
| Seed 1967 | 12.997 | 1.407 | 9.241× | 9.227× | 126/126 | 0 | 3.002× |
| Control pinned | 25.677 | 2.061 | 12.454× | 12.435× | 252/252 | 0 | 3.940× |

Timings are per operation, on two distinct RTX 5090 hosts. Warmup precedes randomized
ABBA or BAAB pairs. The two sides of each pair are averaged per arm. Each cell reports
median times and the median paired ratio. Strict takes the smaller of the paired result
and the ratio of arm medians. Summaries are equal-weight geometric means of cells.
Counts and floors use the strict estimator. 

## Correctness and limitations

Independent CPU concatenation checks every shifted ID, per-client backend index
and guard word. A focused in-tree test mixes a single-token continuation with two
finishing prompts and nonconsecutive table rows.

The common upload of raw IDs, token sampling and subsequent MTP calls are excluded.
The measured baseline targets packed output slices for all clients rather than
reusing the same temporary after each MTP call. Transfer counts and sizes are
preserved. Host scheduling and memory placement affect both arms. Seven pairs
per cell on the screen, eleven on the confirmation.

The standalone comparison uses the dispatch at aeca5ceaa, with the prior 44 proposals
present while preparing the experiments. No full CTest or served throughput result
is claimed. Please check the complete model path before merging.

## Reproduction

CUDA 12.8 with nvcc and a C++20 host compiler. Run in this directory.



~~~bash
bash run.sh 120a 7311 7 > local-7311.csv
bash run.sh 120a 1967 11 > local-1967.csv
~~~
