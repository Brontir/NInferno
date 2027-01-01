Run python3 verify.py here to validate the archived data and reproduce cells.csv.
Extract replay.tgz and copy kits/ beside its contents for the original file layout. The following
instructions refer to the extracted files.

# IQ4_XS A8 Down evidence

This packet accompanies the four-visit IQ4_XS Down change. The source base for screening and the candidate was 3a461a21d015054f7bc0265b35ed5e52ac751239. The later master b42c20b54aa5f62f8a0df03df1446c087076dbf9 has identical MoE and generic operation sources. All reproduction sources are included under kits. Neither model weights nor executables are included.

## Recompute

Run `python3 verify.py > rebuilt.csv` in the extracted directory. The script validates the checksums, geometries, sample counts, correctness reports, graph guards, instruction comparison and controls. Compare with `cmp cells.csv rebuilt.csv`. Raw event times and selected diagnostic lines are under samples. The header table for the pinned public GGUF is in `model-table.json`; type 23 is IQ4_XS and type 14 is Q6_K. The fetcher verifies every byte range and the full weight digest. Only one down projection of one layer is downloaded.

## GPU replay

Use Linux with a compatible NVIDIA driver, nvcc, Bash and Python 3. Extract each kit in a different empty directory. Run each command inside the corresponding directory. A stock GPU name only selects the same bandwidth and SM facts used by the engine when setting shared memory. The production guard uses the compile architecture and layout.

| Kit | Command | Purpose |
| --- | --- | --- |
| realproof | `bash run.sh 120a 9 54899 >run.csv 2>test.log` | Actual guarded dispatch including function identity and independent pinned weight test |
| guard | `bash run.sh 120a 1 55119 >run.csv 2>test.log` | Every superblock codec is compiled, runtime checks cover positive and negative routes |
| early | `bash run.sh 120a 5 54619 >run.csv 2>test.log` | Rejected copy order and staging alternatives |
| four | `bash run.sh 120a 5 54631 >run.csv 2>test.log` | Initial synthetic screen of unrolling, full rows, and activation placement |
| shape | `bash run.sh 120a 5 54647 >run.csv 2>test.log` | Rejected alternative CTA sizes and warp splits |

The first two kits use a fresh CUDA 13.4.59 sm_120a build with -rdc=false for the holdout and routing checks (realproof and guard). For the three screening kits, replace 120a by 86 or 89 for the older boards (CUDA 12.8.93, -rdc=true). A machine already holding the verified public down.bin can place it next to realproof's fetch_public.py, which verifies the file instead of fetching it. The script uses a single 142,606,336-byte IQ4_XS matrix. Rerunning the raw results on a new GPU requires arch facts for that board in the provided boards.inc.

## Interpreting cells

The paired ratio is the median of (a1+a2)/(b1+b2). The absolute times are separate medians of the two event means, so their ratio can differ slightly. The strict ratio is min(paired ratio, best control median/candidate median). A is the ordinary selected baseline. R repeats that baseline. L/M/H are forced 16/32/64-slot kernels. P/F/D/U differ per screen, defined in each immutable proposal.md and arms.cuh. Only realproof U is the final candidate. All candidate outputs are compared with the stock bytes and guard regions. The sampled CPU oracle uses the independent unpacker and a BF16 rounding tolerance.

Skew 0 draws distinct expert IDs uniformly, 1 draws half the candidates from a hot quarter with the remainder uniform, 2 uses cyclical balanced assignment. The gate and router are outside the timed graph. Forced controls regroup their own job lists; no claim that reselecting a job width for both stages makes the layer faster. Cold prompts, end-to-end throughput and generated tokens are unmeasured.

## Machine code

In an x64 Visual Studio developer shell with CUDA 13.4.59, run `sass\check.cmd` from the extracted root. It expands clean subdirectories and compiles the full superblock translation unit with the stock and patched headers. Compare verify-sass.csv with sass/same.csv. The comparison hashes every instruction word including scheduling bits. This is supplementary code-generation evidence on Windows. The timing data is from Linux.

## Summary

## Change

Only the direct four-tile IQ4_XS A8 Down launch on SM120 changes. A full grid gives every participating lane a legal weight row and K block. Start the first activation copy before decoding weights, unroll the four visits and remove those two tail tests. Keep the existing guards for the last partially filled expert job. The same dot product, scales, reduction order, 16/32/64 job selector and 64-slot paired stores run as before.

The guard requires K and activation stride 512, full row tiles, an exact grid, a unit row step, resident weights and, at 64 slots, the existing paired-store eligibility. No model or GPU name in dispatch. Other shapes and relocated banks use the old kernel.

## Exposure

[Qwen3.6 35B-A3B UD-IQ4_XS](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/tree/a483e9e6cbd595906af30beda3187c2663a1118c) has 37 of 40 trunk Down banks at IQ4_XS K512, N2048, 256 experts. Layers 34, 38 and 39 have Q6_K. The packed A8 prefill route at top 8 uses the narrow tile through 384 tokens, the middle through 1024 and the wide tile above it on these boards. Exact activations and short decode stay on their own routes. Sampling one bank does not establish a prompt latency change.

## Independent confirmation

CUDA 13.4.59, native sm_120a, whole-program optimization, real block 8 Down tensor, synthetic activations and expert choices. Each board ran 23 combinations of length and routing using a fresh seed. Nine paired samples alternate ABBA and BAAB. One captured kernel per graph, with graph target identity checked. The stricter comparison takes the lower of the paired speedup and the fastest of four controls divided by the candidate time. Controls include a repeat and original 16, 32 and 64 slot kernels on independently regrouped jobs. Grouping and quantization are outside the timed interval.

| GPU | T2048 skewed, µs before → after | Paired geometric mean | Paired minimum | Strict geometric mean | Strict ≥1.05× |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5060 Ti | 940.58 → 847.71 | 1.115× | 1.068× | 1.096× | 22/23 |
| 5070 Ti | 503.01 → 454.06 | 1.115× | 1.076× | 1.092× | 22/23 |
| 5080 | 434.98 → 393.36 | 1.102× | 1.067× | 1.080× | 21/23 |
| 5090 | 218.85 → 200.51 | 1.084× | 1.050× | 1.061× | 18/23 |

All 92 cells exceed 1.05× against the deployed selector. Against the strict control, 83/92 clear 1.05× and four lose. Every loss occurs at T1024 with uniform random routing. The stock 64-slot regrouping beats the new 32-slot kernel there on all boards. On the 5090 the result is 176.05 → 157.57 µs, while regrouping takes 145.31 µs. The skewed and balanced T1024 outcomes differ. Job width is shared with GateUp, so this patch leaves that decision alone.

## Costs and checks

- The screen did poorly on SM86/89. A noisy 3090 run is kept. Early activation alone and the alternative CTA decompositions also missed the target. The measured specialization is restricted to SM120. No claim for other architectures.
- The 64-slot specialization uses 255 registers and spills 4 bytes in each direction on CUDA 13.4.59. The two narrower variants have no spills. Retest after compiler changes.
- Every run compares all live BF16 bytes, guard regions and a sampled CPU dot product. On a 5080 a second test through the full superblock dispatcher exercised 27 valid calls across three K sizes, three widths and three bias layouts. Another 66 capture-only checks verify guards without running malformed shapes.
- The complete Windows SM120a superblock translation unit kept all 98 existing kernel instruction streams byte-identical and added three. The in-tree MoE test adds K512 and K768 A8 calls with the oracle and cross-width checks. Use `NINFERNO_TEST_MOE_CASE=IQ4_XS down` with `ninferno_moe_test --part layers`.
