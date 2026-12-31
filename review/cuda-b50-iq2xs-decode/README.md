# IQ2_XS short expert Down

The review covers one A16 grouped MoE Down kernel. The CUDA graph starts after routing, job assignment and any weight transfer. No inference throughput, host staging, transfer, graph creation, token latency or prompt performance claim is implied. See [summary.md](summary.md) for all boards, including negative cells, and [cells.csv](cells.csv) for every comparison.

## What changes

The streamed IQ2_XS path on a native-BF16 build uses the 4-by-1 register MMA schedule for a short K loop. Each warp covers 16 output rows. A 128-thread CTA issues both 128-value weight steps of one 256-weight codebook block before decoding either. Accumulation order stays increasing in K. The shared body comes from the existing IQ3 Down implementations. The IQ2_XS decoder retains the existing shared magnitude and parity sign selectors. The only scale change forms 4 + n/4 by inserting four bits and subtracts 3.875 to get (n + 0.5)/4. All 1,015,808 finite half and nibble products agree bitwise in scales.py, including negative zero.

At K=512 the CTA reads 64 × 148 = 9,472 weight bytes. The paired body removes the dynamic job divisor and tail handling and gives the compiler two independent sets of weight loads. A launch bound of four 128-thread blocks requests a budget of at most 128 registers per thread on the measured architectures. It is a compiler constraint, not a measured residency. The scale reformulation alone accounts for little of the gain. Compare C and X in the final kit.

The production launcher requires Down, native BF16, a single 8-slot subtile, step one, whole 64-row tiles, complete blocks at K=256/512/768, matching groups per row and the 4-by-1 schedule with one tile per warp in M and N. Other cases retain the original dispatch. The added host work is scalar comparisons, a build-feature check and a schedule lookup at launch or capture. There are no device queries, synchronizations or extra kernels in the proposed path. The graph timings exclude host dispatch overhead.

For ordinary narrow jobs at K=512, down_schedule_of in moe.cpp sees four 128-value steps. down_r8_rule only selects R8 Down automatically when tensor MMA is unavailable. An R8 GateUp can feed this A16 Down. Explicit plans, wide jobs or other profile decisions can choose a different geometry. The compact #2442 step tile uses one M warp with four or eight K warps, so that launch cannot consume a 4-by-1 Down job. No change to plan ranking or profile selection is proposed.

## Data

All three tensors are from unsloth/Qwen4-35B-A3B-GGUF, UD-IQ2_XXS, revision e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda. In this GGUF, trunk layers 0 through 23 use IQ2_XS Down. Each selected tensor contains 77,594,624 bytes of GGML type 17, dimensions 512 × 2048 × 256. The kits contain manifests and source only. The public fetcher checks the pinned byte ranges and the full tensor digest. The first 24 matching banks describe the weights, not a count of profiled launches.

The activations and routing are generated. The spread test uses 8, 15, 18, 21, 30, 38, 51, 63 and 102 active experts at T = 1, 2, 3, 4, 6, 8, 12, 16 and 32. The intermediate counts model observed distinct-expert counts from tests/fixtures/round_cost/expert_spread.json. The rotated inputs repeat real weights at distinct addresses over a pool exceeding 192 MiB. Timing packs active expert IDs, correctness also keeps gaps. Relocation reverses physical expert order using a device pointer table. Hot runs reuse the same eight experts and addresses. Synthetic K=256 and K=768 use generated weights and 960 rows and are excluded from real-weight aggregates.

Each direct or relocated call launches max_jobs over the original assignment count, including potential empty CTAs. The graph repeats only this kernel. Three warm-up pairs precede alternating ABBA and BAAB event samples. Microseconds shown in the summary are median per-launch averages within an arm. Speedup is the median of paired sums (A1 + A2) / (B1 + B2). Separate arm speedups share a baseline definition but use separate timed quartets. The strong comparison divides the candidate speedup by the maximum of 1, O and B in each cell. It is a conservative estimate subject to separate trial noise. The 28 real cells are weighted equally per board. Real serving frequencies may differ.

## Choice and controls

The archives include the original forecasts. Letters are local to each phase. The earlier label final denotes the first confirmation before the second holdout.

| Archive | Layer | Samples | Seed | Role |
|---|---:|---:|---:|---|
| pilot | 0 | 5 | 39016 | Sign and magnitude selectors, preloads, launch bounds |
| second | 23 | 5 | 47854 | Exact scale, activation lookahead, shared-table controls |
| final | 0 | 9 | 62543 | Asymmetric X vs ordinary-scale C, reversed F and symmetric W |
| bound | 12 | 11 | 74819 | W production launch on a fresh bank, compared with X and existing paths |

A is the current signed direct kernel or generic relocated kernel. O uses the original generic decoder at either address. B extends the existing direct sign decoder to relocated inputs with the original one-subtile body. In the first two screens, C through H test full blocks and preloads. See invoke.cuh and variants.cuh in each archive for each phase's full mapping. Compact selectors, staging preloads, extra activation lookahead and tighter register limits had inconsistent results.

In final, X uses two minimum CTAs for direct and five for relocated. C keeps the same bounds with ordinary scale conversion. F reverses the bounds, and W requests four in both locations. W was selected after observing that matrix. In bound, W uses the actual production entry point and X uses the ablation wrapper. The frozen bound.md protocol requires exact output bytes, an aggregate gain over the strong controls of at least 5% on two boards and no aggregate regression on any, W/X above one pooled over the real cells, and pooled T3/4 rotating direct and relocated W/X at least 0.97. W vs X is a choice inside this optimization, not a separate finding. All adverse comparisons remain in the data.

## Correctness

The driver compares complete BF16 bytes against A for first and last physical banks. A and each candidate use different sentinels. Both surrounding guards must stay intact. The scalar double-precision check reads original 74-byte blocks, uses the CPU magnitude grid, reconstructs parity, checks selected output slots and rows, and allows BF16 rounding on A. The equality check for the other arms has zero tolerance. Cases include bias absent, FP32 or BF16, repeated and sparse experts, T through 257, partially filled jobs, and a producer with programmatic dependent launch on supported cards during checks. Timings use independent launches without PDL. The production guard is exercised with rejected stages, schedules, row tails, nonunit row step, incomplete or oversized K, mismatched group count and two subtiles. The call site uses a lightweight build-feature and schedule fixture. It does not run the complete planner.

## Reproduce

From this directory use Python 3.10+ and a shell. The GPU measurements used native targets with Linux CUDA 12.8.93. Use 86, 89 or 120a as appropriate. The binary name iq4down and numeric fixture field fmt=0 are retained from an older harness. Each archive here builds only IQ2_XS, checked by the byte count, type and raw oracle.

~~~sh
python3 verify.py > rebuilt.csv
cmp cells.csv rebuilt.csv
python3 summary.py > rebuilt.md
cmp summary.md rebuilt.md
mkdir bound-run
tar xzf kits/bound.tgz -C bound-run
(cd bound-run && bash run.sh 89 11 74819 >run.csv 2>test.log)
~~~

The other archives use the same commands with the corresponding sample count and seed. The compiler line at the beginning of each saved test.log comes from nvcc --version. The remaining lines are from that run. verify.py checks kit inventories and hashes, pinned banks, test totals, sampled timing geometry and coverage. The kit verifies the downloaded weight bytes.

## Instruction check

The separate unlinked instruction comparison used Windows CUDA 13.4.59 with MSVC and /Zc:preprocessor. Rebuild both objects with the same compiler and architecture, using the flags in build.sh. With REPO pointing to the patched checkout at the original base, compare the kernel source and the actual translation unit against the driver.

~~~sh
cmp bound-run/src/ops/moe/moe_iq2xs_short.cuh "$REPO/src/ops/moe/moe_iq2xs_short.cuh"
cmp bound-run/src/ops/moe/moe_iq_short_down.cuh "$REPO/src/ops/moe/moe_iq_short_down.cuh"
(
  cd bound-run
  flags=(-std=c++20 -O3 -DNDEBUG -lineinfo -arch=sm_89 -DNINFERNO_BUILD_ARCH=89 -DNINFERNO_BUILD_ARCH_LABEL='"89"' -DNINFERNO_WITHOUT_NVFP4 -Iinclude -Isrc -Igenerated -rdc=true)
  nvcc "${flags[@]}" -c main.cu -o kit.o
  nvcc "${flags[@]}" -c "$REPO/src/ops/moe/moe_gemm_ggml_iq2xs.cu" -o launch.o
  python3 ../sass.py launch.o kit.o
)
~~~

The saved tables show symbol label, static instruction count, LDG, LDS, PRMT, SHFL, HMMA, digest and result. The script compares printed instructions, omitting encoding comments. A match does not require identical binaries across toolkit versions. Before and prod label the IQ3 extraction. The IQ3 sm_89 instructions match. On sm_120a each IQ3 variant differs at exactly one warp-index AND mask, 0x30 to 0x1f0. Both produce the same result after the right shift by one for threadIdx.x from 0 to 127. No IQ3 performance measurement is inferred.

For IQ2_XS, before is the original source at 7764028b47a96fcd99ac52b569fff2ba2e9ca0fa with a minimum extent of one for split-K scratch in the discarded WK > 1 branch. MSVC otherwise rejects the zero-length array with the old concrete schedule alias. The patch instead makes the same schedule a dependent template argument fixed by a static assertion. No generic .inc changes are proposed. Candidate and f denote X production and final kit. Boundprod and bound denote W production and bound kit. The additional kits/compat.tgz contains a README and optional source diffs for testing the two separate Down changes with #2442. Boundcompat is the IQ2_XS source rebased locally onto #2442 aae19c0081ac0579044a0a89e9de03c7f42393aa with Iq2Signs<Base,128> in place of Iq2Down<Base>. A and the corresponding short kernel agree with their kits on both local targets. Rechecking on a different toolkit may yield different static counts or hashes.
