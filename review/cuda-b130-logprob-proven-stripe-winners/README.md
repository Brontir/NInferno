# Certify a sparse logprob collection

The primary result is stripe059 P compared with R on top 2, 3, 5, 10 and 20, mode zero, one and four rows. R includes #2602 and #2608. Compare against T (the same two bucket winners with the initial bit packing) and C (two compressed exact keys using the index within a stripe). The point of the second implementation is to check the tradeoff between reloading a few winning logits and carrying their full precision through the vocabulary loop. The initial ly055 also tested one and three winners and a barrier vote. Its inputs and seed differ from the final run.

Mode 0 draws generated normal logits, mode 1 ties all values, 2 uses 13 discrete values, 3 to 5 exercise exceptional values, 6 places leaders at the end, 7 puts leaders on one stripe, 8 puts three increasing leaders on the same stripe, 9 narrows the distribution around 8 and 10 changes the mean and variance. Modes 128 and 129 straddle the prior shortlist cutoff. All buffers include invalid high padding. The CPU partially sorts the original values and compares log-sum-exp on finite modes. Each variant is also compared byte for byte with the original including output guards and untouched fields. The graphs repeat calls on a fixed row. No weight files or token trace enter these tests.

CUDA compilation follows the non-RDC sampling launcher. In the draft tree the helper text in token_logprobs.cuh is under ninferno::ops. Each replay header isolates one copy in a child namespace. Compare P.cuh after removing that namespace and whitespace. The package has no performance assumption about how often a real model satisfies the shortcut.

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
