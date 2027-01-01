# Ordinary multiblock sampling

Current source 0d77e5400, release non-RDC. CUDA 12.8.93 on SM86/89 and
13.4.59 on SM120a. Measure only operations under test. All logits are
generated and physical columns have 21 extra, very large sentinel values.
Each replay covers 40 operations. The board-specific data list architecture
and pass counts. No private inputs.

## Arms

- C against R changes only the ordinary finalizer when the support cap
  equals one. R already takes the direct partial maximum in this case.
- G against C changes only the row layout for these keys, with one key
  per partial instead of one per 64-key slot. Workspace reservation stays
  constant. The same compact row applies to both greedy and top-one.
- M against R launches 512 instead of 1024 threads in the finalizer and
  loops over up to two partials per lane for greedy rows.
- MG against G tests that same block change with both earlier changes.
  The four rows are independent paired measurements. Do not add ratios.

## Modes and controls

0 measures the two launches together. 1 times just the finalizer, after
an untimed full run of the same arm populates its scratch. 2 and 3 repeat
those two tests with a token mask. Top zero denotes greedy temperature
zero. Positive top uses temperature 0.72, min_p 0.06 and top_p 0.93.
No token counter writes are included in timings. Untimed checks include
counter updates, penalties, mixed configs, masks with a ready release
word, tied and invalid logits, last-partial winners and sizes on either
side of tile/group boundaries. Output guards, scratch guards and group
tickets are checked. The ids must equal the original CUDA output. An
independent CPU argmax also checks unmasked greedy and top-one rows.

The initial standalone harness used an incomplete token-mask configuration
and faulted at the stock kernel. That invalid run has no timings here.
The supplied version rounds mask strides up to multiples of eight words
and publishes a valid ready counter before any launch, as the API requires.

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
