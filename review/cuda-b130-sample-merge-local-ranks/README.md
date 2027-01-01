# Local ranks for the ordinary BF16 sampling finalizer

Read winner086 and winner087 together for the proposed change. Both run the same kit with the same held-out seed on different GPUs. All speedups are relative to M, the finalizer and partial kernel at #2622. MCF uses the patch, MP restores winners from a global gather. Use stage 1 for the finalizer and stage 0 for both launches. The latter includes the unchanged first kernel. The primary domain has positive temperature and K from 2 through 64. Greedy and K=1 are controls using a separate path. No speculative round, token logprobs or single-block fallback timings are in these measurements.

The first forecast is for compact064. Its first-level variants restore ids from tile offsets. MW uses 64 ranks throughout, MN supports narrow lists, MK takes this path only above 32. In rank067 MF applies local ranks only at the second merge. MD uses tile offsets then local ranks. MB uses local ranks twice. The slot072 and slot078 kits compare the simplified gather implementation MP with MD and MB. In cache081 and cache082, MS drops the per-candidate validity check, MC puts the original ids on chip and MCS combines both ideas. See cache-forecast.md for that follow-up. Winner repeats the combined change with the actual updated headers. Pilot packets are not pooled with the final estimate.

The CUDA Graph replays a stage 40 times per event. The sampling input consists of generated BF16 rows at a padded stride. Positive top-k uses temperature 0.72, min-p 0.06 and top-p 0.93. No counts or penalties during timing. Correctness checks also cover masks, counts, penalties, partial tiles, NaN, excluded rows, repeated winners, signed zeros and guards. In the last three packets the additional widths 65535, 65536 and 66049 straddle a 16-bit boundary.

The final audit_merge kernel passes sorted, nonoverlapping lists to the actual new helper. Check both score and id bits of every retained key, including padding, against a CPU partial sort across all list counts from 1 to 32 at each cap 2 through 64, in two data families. The first generates BF16 bit patterns, including zeros, infinities and NaNs ranked as minus infinity. The second stresses repeated scores and token offsets up to 31 × 16384. Some groups end in a single entry. The slots preceding the lists and their invalid tails contain poison. Require 133056 comparisons with no mismatches in each winner log.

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
