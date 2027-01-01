# Single-query depth mix on the narrow Inkling 2 path

This archive contains a failed normalization fusion, a mechanism screen and both confirmation batches. The patch changes only a pair of existing narrow launches. The old wide token path still has priority. The two independent mixes of the message/attention pair in #2562 use another launcher.

## Reproduce

    python3 verify.py > rebuilt.csv && cmp cells.csv rebuilt.csv
    python3 summary.py > totals.csv && cmp stats.csv totals.csv
    python3 check.py /path/to/checkout

Python 3.10+ and the standard library. The source check compares against b27038d0a33fcf277531bd9e3bbe153974ab5e4d. The pilot source was extracted before 2554 and 2563. Its three baseline kernels and CUDA dependencies are unchanged on this base.

Use separate clean directories per kit. Each one fetches the listed small public ranges with digest checks. No tensor bytes are in this archive. Example commands on Ada, replacing 89 by 86 on Ampere and 120a on Blackwell.

    mkdir proof && tar -xzf kits/mproof.tgz -C proof
    (cd proof && bash run.sh 89 9 69531 > run.csv 2> test.log)
    mkdir gather && tar -xzf kits/mhld.tgz -C gather
    (cd gather && bash run.sh 89 7 69413 > run.csv 2> test.log)
    mkdir rejected && tar -xzf kits/mnorm.tgz -C rejected
    (cd rejected && bash run.sh 89 7 69313 > run.csv 2> test.log)

CUDA 12.8.93, RDC, sm86/89. On sm120a use CUDA 13.4.59 with line info and whole-program compilation. Check the actual nvcc banner in test.log. A host version may appear separately in version.log. samples/<kit>/<batch>/<gpu> holds the unaggregated event rows. The second batch intentionally retains repeated GPUs on identical activation seeds.

## What was measured

The GGUF is unsloth/Inkling-2-Mini-GGUF, Inkling-2-Mini-UD-IQ3_XXS, revision 8078d149286eec7193795413b9e0643da6d11fa1. Each vector is a 9,216-byte FP32 range. The norm vectors are exactly representable in BF16. Activations are generated finite BF16 values. The test addresses 24 input planes for 24 visits of the same layer shape inside a CUDA graph. Query and norm weights are reused within each graph. FF=0 with layer 24 denotes the final output query. T spans 1,3,4,8,16 in every timed cell.

- mnorm tests layers 3,6,13,19 and the workspace fixture's 1e-5 RMS epsilon. A is the ordinary sums then output then RMS. W forces the existing wide single-CTA mix on narrow rows, then RMS. D,P,J,F try combining the output with RMS. No fused tail is included in the patch. F was 0.975x across four boards.
- mhld tests layers 1,7,14,20 and output with the GGUF's 1e-6 epsilon. L and P reduce score work with the old scratch pitch. C compacts it, R repeats score work per warp. G shares reads across two or four chunks in one warp. All include RMS. G reached 1.110x across all five runs. The other timings are retained.
- mproof revisits the first four layers and output with a separate activation seed and epsilon 1e-6. A and W are both controls. Z retains 60 floats per chunk and the old producer but gathers across chunks. G uses the compact producer and its original grouping. B uses the next power of two for the number of lanes per group. It stays at two chunks per iteration for six states, uses four for four and eight for two. B is named depth_dense_out in the harness and depth_short_out in the product. The dispatch candidate includes its depth_short_sums producer. norm=0 compares the actual mix-only pair, norm=1 includes the following standard weighted RMS. Neither phase measures host planning or the complete model. A and B have identical launch counts.

For all phases, validate every output byte against A, including output guard words. Validate each live square and dot partial in the last visit for non-W alternatives. Independently estimate the mix probabilities with FP64 dot products. Round to BF16 before RMS and sample every 11th channel on the first and last visits within the stated floating tolerance. This secondary oracle is separate from the byte comparison. The attention and FFN no-message counts follow the six-layer block schedule. mproof additionally forces state counts 1–6 at T2,5,6,7,9,15. For each timed B graph verify both kernel symbols and geometries at each of the 24 visits. The repository test compares the first query to the two-query fallback.

Time each arm against A in alternating ABBA and BAAB order with the sequence of arms shuffled every repetition. Each event interval covers four graph launches of 24 visits. Timings are in microseconds per visit. cells.csv keeps medians of both event times and of the paired ratios. gm5 there is a count of repetitions at or above 1.05. stats.csv reports the geometric mean of the per-cell median paired ratios, and the geometric mean against the fastest existing control per cell, taking the minimum of A from the candidate and W pair, and W itself. ge5 is the number of cells meeting the threshold against that minimum. G_over_arm is a time ratio. Repeated devices each count as a separate observation.

## Reach and code size

The small rows take this branch only for a single output query, at most six states, nine 256-wide chunks and at most 16 rows, after the pre-existing wide grid threshold. In an earlier forward-only graph capture on a 60-SM device, using the synthetic Inkling 2 Mini directory with the independent paired path present, T3 had 68 ordinary one-query sum calls. The counts by Live 2,4,6 were 11,46,11. There were 24 paired sums in a separate path. An actual model can have a different schedule. The benchmark reports per-call savings only.

Compare the CUDA objects before linking with python3 sass.py 89 old.obj new.obj harness.obj. Compile the two complete inkling2.cu translation units from the corresponding production revisions and the final main.cu with build.sh flags and -c. The supplied reference used Windows CUDA 13.4.59. The script compares padded instruction words and normalizes only the harness name of B. Across all three targets all 68 prior kernels match exactly and the six added symbols match the benchmark. This is a local reference check, not a byte comparison between different compilers.
