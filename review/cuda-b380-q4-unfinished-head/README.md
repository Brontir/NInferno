## Path

On an unfinished prompt chunk with no feature tap the output projection reads no
column of the last trunk mix. MTP and checkpoint consumers still need every carried
residual. When the complete stack uses the fast FP16 residual form, combine into
the carry with the same sigmoid, FMA, half rounding and BF16 conversion. A joint call
can take it only when no row finishes. The head runs as usual on any completion,
feature capture, FP32 residual, verification or decode.

## Primary result on Qwen4-35B-A3B

Full Q8 head mixer and residual export versus the single carry launch. Graph replay
with 18 widths per host from 64 through 4096. Both GGUFs (UD-IQ3_XXS and UD-Q4_K_M)
have the same Q8 head matrices and FP32 norm bytes, verified by range reads.
These are real head weights with generated activations. Count the two formats once.

| RTX 5090 | Before µs | After µs | Paired | Strict | ≥1.05× | Slower | Floor |
|---|---:|---:|---:|---:|---:|---:|---:|
| Primary | 49.186 | 6.272 | 7.842× | 7.839× | 36/36 | 0 | 3.204× |
| Seed 37 | 49.687 | 6.326 | 7.852× | 7.852× | 18/18 | 0 | 3.204× |
| Seed 312799 | 48.690 | 6.219 | 7.831× | 7.826× | 18/18 | 0 | 3.204× |

Timings are per operation, on two distinct RTX 5090 hosts. Warmup precedes randomized
ABBA or BAAB pairs. The two sides of each pair are averaged per arm. Each cell reports
median times and the median paired ratio. Strict takes the smaller of the paired result
and the ratio of arm medians. Summaries are equal-weight geometric means of cells.
Counts and floors use the strict estimator. 

## Correctness and limitations

Each destination word and a trailing guard are checked against a scalar device
oracle with explicit rounding. The reference invokes the production Q8 launch and
the shipping export kernel. The HC test checks the new public operation against
the full mix and the host BF16 conversion of the half residual.

The common trunk, following MTP and state transfers are outside the timing.
A single chunk that finishes the request still needs the head. No effect is
expected on decode, observed taps or invariant arithmetic. The first run used five
pairs per case and the confirmation eleven.

The standalone comparison uses the dispatch at aeca5ceaa, with the prior 44 proposals
present while preparing the experiments. No full CTest or served throughput result
is claimed. Please check the complete model path before merging.

## Reproduction

CUDA 12.8 with nvcc and a C++20 host compiler. Run in this directory.

Run the following command first. It reads only the three head tensors via the public model URL. Both copies must match the pinned digest.

~~~bash
python3 head.py
~~~

~~~bash
bash run.sh 120a 37 5 > local-37.csv
bash run.sh 120a 312799 11 > local-312799.csv
~~~
