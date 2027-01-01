# Ordinary sampler finalizer

Use dist046 to evaluate this draft. G starts from the contiguous winner layout in #2607. M halves the launch width. Y runs the ordered prefixes within one warp. YM is the combined patch. The earlier sw037 explores normalization loops, W and X use per-thread trip counts, Y uses a fixed unroll, Z predicates the high half. All ratios in cells.csv compare to G. The two trials use distinct seeds.

The final graph has 40 repetitions per CUDA event. Stage 1 times the finalizer alone with partials produced before each measurement. Stage 0 uses both launches. The sampled rows use generated BF16 logits with a padded stride, no mask or penalties for timings, temperature 0.72 for positive top-k, min-p 0.06 and top-p 0.93. Top zero denotes the zero-temperature control. Counts are disabled for timing and checked separately. Compare the selected ids, counts, completion tickets and guards. Exercise masks, repetition and presence penalties, ties, NaN and fully excluded columns in correctness checks. All four final arms see the same inputs.

The distribution probe uses the exact candidate prefix code separate from sampling. For each of 63 values of the cap and 512 configurations compare the support count and the bits of every retained probability against sampling_normalize_support. The inputs include repeated values, infinities and power-of-two cutoffs. The 64 threads in the probe suffice for every rank. The production launch has 512. Verify zero mismatching lanes in the distribution line in each dist046 log.

Only the ordinary multiblock kernels participate. The compact single-block fallback, token logprobs and speculative acceptance are out of scope. Compile the isolated CUDA sources in the kit. The repository test covers the actual launcher.

## Replay

Each manifest entry names its kit, GPU architecture, round count and seed.
Extract the named archive in an empty directory on a CUDA machine. Use the
CUDA release from the corresponding text log, with CUB on the include path.
Within the extracted directory run

    bash run.sh "$arch" "$rounds" "$seed" >run.csv

The script verifies source checksums before compilation. Match its PASS
record before looking at timings. All source data are generated in memory.

From the review directory, run python3 verify.py > rebuilt.csv then
diff -u cells.csv rebuilt.csv. The verifier checks the manifest, round
counts, finite positive timings and hashes. Times are microseconds per
graph operation, excluding capture, warmup and correctness checks.
Within each paired round take the arithmetic mean of the two event
measurements per arm. Cell latency is the median of those means. Cell
speedup is the median of the paired before/after ratios. Aggregate ratios
use equally weighted geometric means. A ratio above one is faster.
Individual cells, including losses, are in cells.csv.
