# Reuse NVFP4 sign decoding on the A16 Down step tile

Run Python 3.11+ from the unpacked evidence. The timing kit expects a Linux host with Bash and CUDA 12.8 at SM 86 or 89. No model bytes are bundled. The manifest in each kit pins a public file and byte intervals. The fetch script validates SHA-256 before use. Budget about 195 MB of network input for n3.

    python3 verify.py > computed.csv && cmp computed.csv cells.csv
    python3 summary.py > computed-stats.csv && cmp computed-stats.csv stats.csv
    python3 check.py /path/to/branch
    mkdir n3 && tar xzf kits/n3.tgz -C n3
    (cd n3 && bash run.sh 86 9 76249 > repeat.csv 2> repeat.log)

Use 89 on Ada. A successful call prints both exhaustive and ordinary PASS counters to stderr. For a fresh repeat of n3 set 1 use seed 76189. The same test with set 2 uses 76249. To confirm the count of physical banks without the full model fetch only its GGUF header.

Save bytes 0 through 11979967 inclusive from https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/8078d149286eec7193795413b9e0643da6d11fa1/Inkling-2-Mini-UD-IQ3_XXS.gguf to header.bin.
    python3 metadata.py header.bin > table.csv && cmp table.csv tensors.csv

## Scope and arithmetic

Each step tile computes 16 rows and takes a single 8-slot subtile. The template supplies a complete per-architecture decoder to launch_step_tile in both control and candidate. The same headers, launch, epilogue, shared memory, job counts, constants and reduction order are used on both sides. The harness asserts the launch succeeded. It supplies host feature facts and bench-only schedule data to isolate the operation. It does not time the planner or make a claim about the full application. check.py cross-checks the decoder extraction and every packaged production header. The normal A16 path takes the W4 schedule at K=1152 (18 steps), the invariant plan takes W8 at short lengths. W4 and W8 can round differently. Measure each against itself. A more favorable R8, tuned shape, alternate policy or wider path in a real model can remove this opportunity. Other K and M satisfying the same structural dispatch guard use the same decoder. The reported network measurements cover one file and shape.

Outputs are BF16, with unlike canaries on both sides. The CPU reference uses raw GGUF bytes and checks 59,520 values per completed n3/n4 run. Exhaustive comparisons use all 2^16 packed code words at all byte scales in all four pair positions, including negative zero, against the generic decoder. The exhaustive test checks pair outputs only. The real proportional scale and signs also travel through the full projection. The moved case constructs genuine pointer tables in reverse physical order and reverses the divisor mapping. The integration test in the repository compares against two-subtile jobs at fixed schedule including a biased case.

## Measurement

Each replay contains twelve launches. Pair one A measure on each side of the candidate or use the reverse order, randomly per repetition. Pair speedup is (a0+a1)/(b0+b1), reported per cell as the median over repeats. The trial logs are run.csv, test.rc and test.log with remote temporary names sanitized for the failed fetch. Device code was compiled with the RDC policy of this MoE translation unit. version.log records the toolkit.

- Spread 1 uses the actual norm, router and correction on synthetic inputs to order live experts. The activation rows are synthetic. Each replay uses the same placements.
- Spread 0 forces the same eight experts for all tokens, exercising longer per-expert jobs.
- Spread 2 repeats the router histogram but rotates expert ordinals by 29 per launch. The byte oracle in every arm covers launch zero before capture. The other rotations are only a cache sensitivity control.
- The short metric uses T1 through T8 direct router placements, both W4 and W8. The all metric adds the moved cases at T4 and T8, repeated and rotated traffic, T12 and T16, and T24 and T32 at W8.
- The cross-order comparison takes the faster old W4/W8 median and the faster new W4/W8 median per GPU, T and seed, for direct router placements T1 through T8. It measures the opportunity even if a different sum order were allowed. No runtime selector is proposed.
- stats.csv pools equal cell weights. Some GPUs were measured twice with different seeds. Times are separate medians over cell times. Their ratio need not equal the geometric mean of paired ratios.

## Trials

| Kit | Block | Seed | Reps | Comparison |
|---|---:|---|---:|---|
| nfp | 8 | 76103 | 7 | A current, B shift sign PRMT, C native conversion and PRMT, D/E/F multiple trips |
| n2 | 16 | 76143 | 7 | Raw sign selector and cache hints vs A/B/C. One fetch failed before running. |
| n3 | 9 | 76189 and 76249 | 9 | P selected production sign PRMT on both, shift scale on Ampere and native conversion on Ada |
| n4 | 9 | 76211 | 7 | Another P repeat plus H/J/L/G early divisor experiments |

Only P in n3 and n4 contributes to the confirmed result. Names in the two early screens are local to those screens. They explored alternative code generation, used separate scale fixtures and random placements, and did not explicitly synchronize pageable uploads with the nonblocking stream. The later kits synchronize, include the real scalar and router side tensors and assert the live launch. The early-divisor arms make extra assumptions about the specific input and are excluded from the patch. Their small advantage over P in this fixture is retained in the data.

## Local code generation check

sass.csv was generated separately under Windows MSVC CUDA 13.4.59 with no device execution. Compile src/ops/moe/moe_gemm_nvfp4.cu before and after the patch and n3/main.cu to objects using flags from n3/build.sh with -c, the appropriate include directories and -rdc=true. Run

    python3 sass.py 86 old86.obj new86.obj bench86.obj 89 old89.obj new89.obj bench89.obj > alternate.csv

The tool prints differences for every unrelated symbol and each timed production kernel to stderr, comparing instruction words including padding. Toolkits and build options can change codegen and scheduling.
