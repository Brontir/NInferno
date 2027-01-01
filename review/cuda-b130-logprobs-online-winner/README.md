# Logprobs for a single alternative

Against the coarse-rank parent. The harness spells out the original header plus
the same static bounds as the PR. The minor clang-format changes are whitespace.
Compare each arm against S from the parent, including fallback speed.

- B keeps a separate path in the first loop and then shares the reduction.
- H inlines a complete separate top-one path.
- N is the proposed out-of-line device path. It leaves the general loop
  independent. On all-minus-infinity rows inactive lanes start with ids at
  or above the sentinel, so the first live id wins. Signed zeros tie.
  The original LSE math and stripe/reduction order stay intact.

Modes are normal logits at standard deviation 3.5 (0), flat (1), thirteen
discrete values (2), late leaders (6), and tied winners (127,128,129).
CPU partial sort checks ids. Double LSE checks ordinary modes 0/1/2/6
within 1e-3. Every arm must byte-match the parent, even on non-finites,
invalid sampled ids, masked padding, disabled rows and unused fields.
Each ABBA/BAAB round uses 12 graph nodes for the primary domain sizes.
The two RTX 3090 measurements use the same seed.
Neither is an independent distribution. Report all acquisitions.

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
