# Unpack both affine planes of Q4_K and Q5_K embedding rows

Use a Linux checkout at the individual proposed commit, its base
016320005cffdffbe23c87a0277f0f85c59404f3, Git, Python 3.10+ and CUDA 12.8 or later.
Select the GPU architecture for the local build, e.g. 86, 89 or 120a.

    python3 replay.py /path/to/checkout 89 17 5 > screen.csv
    python3 replay.py /path/to/checkout 89 937 11 > confirm.csv
    python3 summarize.py > check.csv
    diff -u summary.csv check.csv

The replay driver checks the source hashes, compiles the original and proposed kernel bodies
in separate namespaces with the checkout headers, and runs an isolated comparison. The timing
CSV contains this candidate only. A failed runtime or numerical check stops that run. Rebuilding
a single comparison can change code layout and clock conditions relative to the screening suite.

Cases encode width (2048, 2816, 3072, 4096, 5120, 5376 or 6144), codec (0 Q4_K, 1 Q5_K),
tokens, id pattern and BF16 output offset. Token counts span 1 to 2048 with both neighbors of
the full-tile threshold. Pattern 0 samples 256 initialized ids from both ends of a table with
248320 or 262144 rows. Pattern 1 repeats id 31, retaining last and first ids for the first two
positions. Pattern 2 shifts the output by 18 instead of 16 BF16 words. Primary means full
coverage with aligned output. Offset and short grids are controls. Graphs repeat 32, 8 or 4
launches for fewer than 32, fewer than 256 or more tokens respectively.

The result CSV keeps both individual times in each arm, their means, pair order and the cold
flag. A flip of zero gives ABBA and one gives BAAB. The oracles column is a count of checked
positions or keys in a case, recorded once per timing pair. The companion audit file lists
successful numerical checks by GPU. Python versions can differ in the last printed decimal
of a geometric mean.

CUDA events bracket graph replay. Before and after are geometric means of per-cell median
microseconds. The paired column uses the median ratio of the two arm means per cell. Strict
substitutes the faster of the two stock times in every pair. Ratios are then geometrically
averaged with equal weight per cell. Counts and floors use the strict metric. The 2% control
regression check uses paired time to avoid charging stock measurement variation as kernel
cost.

Both arms have to match every BF16 word of an independent CPU calculation. The host decodes
scale and minimum fields byte by byte, assembles the high bit and computes the affine value
with a fused multiply-add. Include random packed bytes, negative and positive finite group
scales, unchanged ids and output red zones. The public embedding test covers the cutoff and
its lower neighbor, a partial tile and an offset destination.

Isolated launch_packed paths with unrelated template instantiations and host validation
omitted. These are synthetic unpadded embedding tables. They do not measure an entire prefill
or a loaded model. Sixteen outputs per lane were slower than eight in the screening aggregate.
A first shared screen stopped on Q6_K signed zero because the CPU checker multiplied the
integer factors first. It was excluded. After correcting that checker the full screen passed
without changing the CUDA computation. Following the isolated run, the same computation moved
into a dedicated header and the host gate was re-anchored to compose with earlier embedding
proposals. A separate integrated check covers that placement.

The frozen proposal is in forecast.md. Its JSON holds the timestamp and SHA-256 of the entire
kernel-proposals file with that proposal inserted at the original base.

Confirmation by route in by-route.csv covers Q4_K at 2.050x strict (0/330 slower, minimum
1.427x), Q5_K at 2.069x strict (0/330 slower, minimum 1.513x).

Additional check with the earlier embedding drafts including #2875 and the current three GGML
gathers staged together. The stronger combined dispatcher retained the generic quartet for
these formats. Both arms include the prior drafts. For this format, seed 16547 with 11 pairs
gave RTX 3080 1.754x, RTX 4060 Ti 2.285x, RTX 5080 1.762x, RTX 5090 1.363x and 1.761x pooled
strict (874/880 at or above 1.05x, 3 slower, minimum 0.228x). The additional CSVs are separate
from the isolated table. Run integrated.py with the same arguments as replay.py and this seed.

Repeated the entire integrated grid at the same seed with 19 pairs on RTX 4060 Ti 2.238x, RTX
5080 1.759x, RTX 5090 1.491x. The repeat is 1.804x pooled strict (658/660 at or above 1.05x, 1
slower). The previous integrated minimum at 5376_1_206_0_16 on RTX 5090 was 0.228x and
repeated at 1.213x. The repeat minimum was 0.999x on RTX 5090 at 3072_1_343_1_16. Six of the
previous 22 individual candidate measurements at that minimum were isolated long replays,
visible in the raw times. Their cause was not established. Keep both samples and their
separate CSVs. The complete staged CUDA launcher with the three candidate headers also passed
an SM89 NVCC compile.
