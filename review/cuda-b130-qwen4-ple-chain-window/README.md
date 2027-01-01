# Commit a Qwen4 PLE chain

Use final058, arm Q, for the proposed branch. Restrict dispatch to B times channels at most 32,768 (at most 256 CTAs) and aligned null-parent calls. The benchmark forces the kernel outside that range as a negative control. The wider production calls still go to R. Window053 compared a pointer-select implementation L, a nine-plane implementation W, and a three-group implementation C. That experiment identified the large-window losses. Final058 uses a new seed, the vector-load form Q and eight additional widths including 32,512 and 33,024 around the launch limit. R is the existing parent walker with parents null, W the equivalent nine-plane prototype, C the 3-plane 64-lane option. The earlier series retain scalar layouts (ple031), vector widths (planes034), different lane counts (chain043 and chain045), and a special newest row (eight048). All timings compare against stock. Two chain runs include 3070. They are separate and do not enter the final aggregate.

The model executor passes no parent vector. Use 8192 channels for the principal series, B 1, 2, 4 and 8, T 1, 3, 4, 8, 9, 10, 17 and 32. The additional 4096, 12288 and 16384 widths probe scaling. For tip 0 commit the first row, 1 the last, 2 a random accepted row, 3 reject all, 4 commit up to index two and 5 alternate last and rejected. Tip 5 at batch one is active. The all-rejected control touches no state and is reported separately. Rows are generated in memory. There is no model data in the transfer.

For window053 and final058 compare the full slot and history buffers with a host oracle including ignored tips, raw FP32 bit patterns, slot remapping, guards, padded pitch, one or two tokens and disabled history. Use a 32-node CUDA graph, rotating eight state and input addresses for active cells. Source values are constant within a timing cell. State evolves in place. Every trial alternates ABBA and BAAB. The earlier scalar screen uses a single address. Compile with relocatable device code. The production op keeps the generic kernel for explicit parent vectors and unaligned buffers.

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
