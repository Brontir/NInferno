# Qwen4 HC Up with Q6_K codes

This packet compares the exact, fused rank-256 hyper-connection Up against #2449 at 20db25429e98769ce86ad090520ecebff774fe8b. Each lane unpacks four Q6_K integer codes. The proposed expansion inserts 0x43 beside each code, yielding exactly 128 plus the code in BF16, then subtracts 160 with a packed BF16 FMA. Every integer from -32 through 31 is exact, with positive zero at code 32. The scale, MMA, sigmoid and final stream order are the same. Dropping the requirement of eight resident CTAs in this one family avoids spills from the low, high and scale planes.

The proposed change is confined to the fused tensor-core Q6_K Up at T=1..8 on serial builds. It leaves the early-launch path on SM90 and later, wide calls, the Down kernel, other weight formats and the int8 fast path alone. The hardware measurements use SM86 and SM89 for that serial path. This is a kernel and a pair of kernels on generated residuals, not an end-to-end generation benchmark.

## Files and commands

~~~sh
sha256sum -c SHA256SUMS
python3 verify.py > recomputed-cells.csv
cmp cells.csv recomputed-cells.csv
mkdir repeat
tar xzf kits/confirm.tgz -C repeat
(cd repeat && bash run.sh 86 11 83839 > run.csv 2> test.log)
~~~

The offline verifier checks source, sample inventory, public-range checksums reported by the harness, graph matrix, device, widths, timings, every forward/reverse pair and all required success lines. It recomputes cells.csv without a GPU or a download. It cannot independently redo a GPU byte comparison from a success line. Repeating the actual launches requires CUDA, Python 3 and the two public weight ranges below, or public access to retrieve them. Linux measurements used CUDA 12.8.93. Run each kit in a fresh directory.

| Kit | Seed | Pairs | Measured boards | Role |
| --- | ---: | ---: | --- | --- |
| screen | 82901 | 7 | 3090, 4090, 5080 | Exploratory, generated weights, T=1,2,4,6,8,12,16 |
| real | 83077 | 9 | 3090, 4070 Ti, 4090, 5080 | Real block, unguarded proposal, T=1..8 |
| confirm | 83839 | 11 | 3060, 3080, 4070 Ti | Real block, final serial guard, T=1..8 |

Pass 86 for RTX 30, 89 for RTX 40 or 120a for RTX 50, then the pair count and seed shown. The first screen used -rdc=true everywhere. This differs from the full SM120a deployment. Its 5080 timings have no role in the final claims. The real and confirm kits use the CMake choice in cmake/NInfernoTargets.cmake and src/ops/qwen4_hc/sources.cmake, with RDC on generic SM8x and without it for the full SM120a build. The non-RDC 5080 trial regressed and led to the serial-only guard. There are no SM75 runtime claims.

## Actual data and path

The public source is unsloth/Qwen4-35B-A3B-GGUF, revision e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda, UD-IQ2_S, first shard. The real and confirm kits fetch the two contiguous tensor ranges for block 20, attention and FFN. They contain both Q8_0 Down+inject and FP32 norm pairs (4,591,616 bytes) and both Q6_K Up matrices (3,440,640 bytes). Each exact HTTP 206 range, its digest, the component tensors and the manifest are checked. The manifest also records a candidate draft-layer Q4_K range from UD-IQ2_XXS, skipped by the downloader. No weights are bundled. Supplying the two verified files q6dn.bin and q6up.bin in the extraction directory skips network access.

Header counts at the pinned revision matter here. UD-IQ2_S and UD-IQ2_M both use Q6_K Up for all 80 trunk mixes. UD-IQ2_XXS and UD-IQ2_XS use Q8_0 Up there, with Q4_K on the extra layer. A label like UD-IQ2_XXS alone cannot identify the HC format across revisions. The fast int8 path can take Q8_0 Down and uses a separate projection. Use the invariant profile for the tested route. The two measured matrices come from one layer of UD-IQ2_S. No UD-IQ2_M performance or draft-layer gain is inferred.

The optional command python3 coverage.py reads four public GGUF headers, about 44 MB total, to reproduce coverage.csv. Each header is pinned by digest. GGML types 8, 12 and 14 denote Q8_0, Q4_K and Q6_K respectively. These header reads are separate from the benchmark download.

The harness unpacks raw GGUF blocks into the row split Q8_0 and planar Q6_K layout in weights.cuh. The hardware audit compares all 67,108,864 codes in 32 disjoint matrix positions to the original scalar expansion, including both BF16 words and FP32 factors for each four-code group. The two unique matrices belong to the attention and FFN sublayers of one transformer block. Residuals, incoming inject values and block inputs are generated. The Combine entry updates the residual and performs Q8 Down. The dependent Up consumes that actual output. The isolated Up tests then reuse the same activation, norm and residual buffers. The pair is timed directly and its time must not be added to Up.

Both arms call the kernel payloads, dimensions, cluster fit check and launch attributes from the production shapes. The harness directly supplies parameters and scratch, and does not run the loader, top-level policy, or an entire model. It compares mixed BF16, residual FP32, low-rank activation, inject and inverse RMS bytes, guard words and zeroed tickets across all arms before and after timing on the rotating graph. The repeated-address graph is a cache comparison. Both graphs run 32 calls per event, rotating through 32 disjoint slots after a 192 MiB scrub outside the event (cold), or warming and replaying slot zero (warm). Only two unique pairs of matrices are used.

## Controls

| Arm | Real and confirm kits |
| --- | --- |
| A | #2449, four warps with the original launch bound |
| B | Proposed four-warp Q6_K unpack and relaxed bound |
| C | Four warps, original scalar unpack, relaxed bound. On SM120a this is already A |
| E | Eight warps, original scalar unpack, relaxed bound. Only legal where the activation staging has a whole number of pieces per warp, T>=2 |

The control in cells.csv is the fastest of A, C and E for each case, ranked by the median of paired A-to-arm ratios. C and E are alternative builds, not the dispatch in #2449. The original A remains the before time. Arm times are medians of nine or eleven forward/reverse pair means in microseconds per call. Each speed ratio is the median of same-pair old time divided by new time. The order is shuffled for the forward leg of each pair and reversed for the next. Aggregate speedups are geometric means of the cell ratios minus one. The admitted column marks the final serial path in the two real-weight runs. The 5080 trial is explicitly excluded. All recordings remain in the packet.

In the earlier screen, A is parent, B vector unpack with original bounds, C relaxed four-warps, D vector unpack plus relaxed four warps, E and F relaxed eight warps without and with vector unpack, and G and H delayed vector unpack on four or eight warps for early-launch builds. C and D only ran where the original register limit applied. Eight-warps were sampled for T>=4. Q4_K did not show a sufficient incremental gain over the occupancy controls, Q5_K lacked verified trunk coverage, and the 16-column tile regressed in some cases.

## Code isolation and repository tests

~~~sh
python3 compare.py > recomputed-instructions.csv
~~~

This optional compile-only comparison builds the full original translation unit, the pre-guard trial and the final one from the kits, plus the real benchmark for its active trial architectures. It checks .text section bytes within the same compiler and target. On Windows CUDA 13.4.59 all 70 SM75 and 118 SM120a sections in the proposal matched the parent. SM89 retained 117 of 121 and changed only Q6_K Up at tile widths 1, 2, 4 and 8. The changed trial sections and their originals match the real benchmark on both SM89 and SM120a. The hashes in instructions.csv identify that Windows run. Compiler releases may allocate registers differently.

The project test ninferno_qwen4_hc_test already checks consistency across widths. This patch adds two captured Q8_0 Down and Q6_K Up chains under the invariant policy at T=3 and T=7 on the fused path. The changed test passed an MSVC syntax check. The linked project test and full suite were not run here. The runtime evidence comes from the standalone kernels above.
