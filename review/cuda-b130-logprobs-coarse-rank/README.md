# Rank the leading logprob bucket

Release, non-RDC, matching sampling.cu. R is the current implementation at 0d77e5400.
**S versus R** measures this change. AS versus S experiments with carrying
the first winner id through the log-sum-exp loop. That second change
slows the other top counts. It is not in this patch. The S source in
the kit uses literal 128. The patch names this constant, adds compile-time
bounds and adjusts comments and formatting.

Modes are 0 normal BF16 logits with standard deviation 3.5, 1 flat, 2
thirteen discrete logits, 6 late leaders and 127/128/129 tied leaders.
The physical stride adds 13 sentinel logits outside the active vocabulary.
There are 12 graph nodes per replay for ordinary domains, 24 below 70K and
5 above 300K. Each round measures ABBA or BAAB with randomized arm order.
The untimed part also exercises non-finites and mixed requests. CPU
partial sort checks the ids. CPU double LSE checks the finite modes
0/1/2/6 within 1e-3. Every arm must match all bytes of the CUDA reference,
including sampled values, untouched fields and guard rows.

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
