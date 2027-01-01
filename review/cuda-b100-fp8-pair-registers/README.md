# CUDA quantizer measurements against 67c01e1615794364271e4882c80ebf664e36d1f8

Each folder in runs/ is a single GPU session. runs.csv identifies the input seed,
round count, kit and content hashes. To validate from this directory, use Python 3.10+.

    sha256sum --check --quiet SHA256SUMS
    python3 verify.py > rebuilt.csv
    cmp cells.csv rebuilt.csv
    python3 checks.py > summary-new.csv
    cmp summary.csv summary-new.csv

For a fresh measurement, extract a single kit in an empty directory on an SM120
GPU under Linux with CUDA 13.4.59, the CUDA driver development library and a
C++20 host compiler. Use its own working directory. Arguments are architecture,
rounds and seed from runs.csv. No model files or network required. The kit
contains the production headers needed to compile each probe. The generated
BF16 arrays exercise padded and contiguous strides. The operation tests also
cover zeros, unusual BF16 words and nonmultiple launch counts. The measurement
is per kernel or the stated graph, never a server or throughput benchmark.

Each time is a CUDA event interval over a graph divided by its invocation
count. For each round we average the times of the same arm in the two opposite
orders. The before and after columns are separate medians. Speedup is the
median of the paired before/after ratios. Each cell has the same weight in
the geometric mean. The pilot controls are retained separately. The proof
and repeat use a fresh seed and a different invocation order. No timings
are removed for being slow. Each successful row requires matching device
output, guard and scale checks. Check the raw run logs for compiler resource
reports and exact test shapes. L2 residency is not enforced by the same-buffer
runs. Their larger inputs and outputs can exceed the cache capacity.

## Row-scaled FP8, two activation terms (decision 441)

    tar -xzf /path/to/kits/proof.tgz
    bash run.sh 120a 11 94937 > time.csv 2> test.log

For repeat.tgz use 9 and 95173. Both contain the same code. For pilot.tgz
use 7 and 94901. The pilot compares the original with reduction alone, four
retained uint2 groups alone, both, and an eight-group control. Above 4096
only the original, reduction and eight-group arms are tested. Rotating means
cycling up to 64 disjoint inputs and outputs, which may still fit in L2.

In proof/repeat, arm 0 is the old kernel and arm 1 the proposed kernel from
src/ops/fp8_pairs/fp8_pairs.cu, including their host launch expressions.
We inject a fixed prefill profile, a null kernel-description sink, the real
device ordinal from CUDA and a throwing error check. The quantize scope
compares both E4M3 planes, their scales, the padded rows and guards, including
an input containing every BF16 word on larger shapes. The project scope uses
finite FP8 inputs with a complete Store projection, FP32 row scales, schedule
4, and the same two-term native TMA tile for both arms. One and two graph
nodes respectively are checked per call. This bypasses model selection and
allocator setup. Project rows at K=2688 and 4096 are 10304 and 2688, the
two widths from decision 441. Smaller controls have 256 rows.

An earlier preflight used unrestricted synthetic codes including the E4M3
NaN byte 127 and stopped on the original projection. The listed full calls
sample only finite weight codes. The different early pilot on the development
machine had a race between initial pageable uploads and a nonblocking stream.
All published runs wait for those uploads outside the event interval.
