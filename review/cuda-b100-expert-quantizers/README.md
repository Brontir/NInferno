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

## MoE activation kernels (decisions 421 and 433)

    tar -xzf /path/to/kits/proof.tgz
    bash run.sh 120a 11 95733 > time.csv 2> test.log

For pilot.tgz use 7 and 95479. Two independent kernels share one timing
driver and one archive. Filter scope=a4x2 for NVFP4 experts and scope=mx8
for MXFP4 experts. No graph runs both kernels. Only the matching kernel and
its matching public launch wrapper change in each comparison. The proof
extracts the two production activation sections and host launch functions
from src/ops/moe/moe_a4x2.cu into distinct namespaces. It uses the original
MoeW4a8Buffers and a local CUDA error check. The matrices are synthetic
BF16 activations. No expert weights enter either kernel. T is the number
of input rows to the quantizer and can differ from prompt tokens for Down.

A4x2 controls include the paired decoder, sharing the maximum across scales
and both together. The old path and paired decoder each compute all four
pairs of scales in the same order. Check every output byte, both scale
planes, row multipliers, inactive regions, guards and the input.
MX8 controls compare one thread per block with two or four cooperative
lanes and a packed BF16 magnitude reduction at each width. One lane of a
pair owns each 16-value group. The stored scales are still one byte per
32. Check the unchanged interleaving, including zeros in padding.
K=2880 is the gpt-oss width. The wide tile starts at 1536 input tokens for
the 32-expert, four-choices case. Smaller direct launches test the contract
and tails only. A complete layer also reads weights, runs the expert matrix
products and routes tokens. None of these is timed here.
