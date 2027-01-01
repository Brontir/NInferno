Run python3 verify.py here to validate the archived data and reproduce cells.csv.
Extract replay.tgz and copy kits/ beside its contents for the original file layout. The following
instructions refer to the extracted files.

# IQ3_S grouped Down, independent controls and holdout
Target source 0d77e540047a21c940d3b6f7c04d5eec3e916f86. The initial screen was on 20195e746, before decisions 447 and 466. The second screen and final tests use the updated source. The FP16 bank predicate in moe.cpp admits NVFP4, Q4_K and Q5_K on SM86 and SM89, not IQ3_S. The grouped fast IQ3_S path is still reachable at 64 slots. The test passes a published bank with contiguous planes, whole 64-row tiles, aligned BF16 output and no requested CTA override. Neither the direct call nor the timings bypass any data movement *inside* the measured kernel.

## Reproduce

From the extracted directory, Python 3 with no third-party packages.

    python3 verify.py > rebuilt.csv
    cmp cells.csv rebuilt.csv

The script checks file digests, SASS identities, every run's seed, arms, controls, shape coverage, trial count and mismatch totals. The samples retain every timing including misses. The logs keep only compiler, kernel, launch metadata and pass/fail summaries.

Use a separate empty directory per kit. The CUDA flags are O3, line info, C++20 with RDC on SM86/89 and whole-program on SM120a, matching this operator's build. The individual logs include compiler versions. For the most recent source, for example on RTX 4090, use

    mkdir run
    tar -xzf kits/wide49.tgz -C run
    cd run
    bash run.sh 89 9 55967 >run.csv 2>test.log

Run commands use the architecture argument 86, 89 or 120a. Odd sample counts only. The setup verifies the public GGUF range against its pinned SHA256. No tensor bytes are in this archive. Allocate about 1 GiB of GPU memory. Regenerating the timings requires a CUDA device, compiler and network access to the named public model or its verified down.bin. The model metadata summary is in model-table.json.

| kit | sample count | seed | role |
| --- | ---: | ---: | --- |
| signed | 7 | 55931 | Initial static sign and index screen, no production changes. |
| zipped | 9 | 55949 | New base, placement and width ablations. Three earlier attempts with an even count failed argument validation before any trial and had no data. |
| grid49 | 9 | 55967 | Production helper on SM120a. Launch predicate initially restricted at compile time. |
| wide49 | 9 | 55967 | Same kernel with the shared native BF16 predicate, adding the SM86/89 evidence. |

The combined candidate is iq3swide.patch and the test is test-iq3sdown.patch. The first, architecture-limited iq3sdown.patch is included only to identify grid49. From the extracted root run `bash check49.sh > rebuilt-sass.csv` with Linux CUDA 13.1.115 to rebuild verified.csv. This compares all complete instruction words of the scoped staged GateUp, IQ3_S Down controls and the proposed Down in the three test programs. The SM120a candidate in grid49 and wide49 is identical and the scoped preexisting kernels match the stock build. These checks cover the listed device functions, not linker layout, host code, other compilers or the rest of the binary.

## What was measured

One real layer from unsloth/Qwen4-35B-A3B-GGUF UD-IQ3_XXS (e1bd2361), blk.32.ffn_down_exps.weight of 115,343,360 bytes, K512, 2048 output rows, E256, top eight. Sixteen trunk banks use this format at that geometry. Each invocation uses seeded activations and one of three artificial routing distributions. Skew 0 samples uniformly, skew 1 favors a quarter of the experts half the time, skew 2 balances expert counts. The real model's token routing and cache contents were not replayed. Each complete confirmatory run uses 19 real-weight shapes and eight extra synthetic shapes (K256,768,1024,1536, 1024 rows). The latter are reported separately.

For each shape, the harness compares every BF16 output byte to the shipped operator with different initial sentinels, checks output boundaries and compares a subset against a scalar unpack and dot product. The held-out kit also checks F32 and BF16 biases, 16/32 fallback, rejected layouts and graph kernel identity. The launched candidate is the actual production helper. The surrounding host selects the applicable branch for this one format. Other formats are absent from this benchmark. Quantization, routing, grouping, host allocation and graph construction are outside the timed interval.

A is the current dispatcher. R repeats it, L/M/H request 16/32/64 slots on equivalent regrouped jobs. Widths retain the same token-to-expert order. Each arm gets its own paired A time from alternating ABBA and BAAB groups. Arm order rotates. In cells.csv, stock_us and candidate_us are medians of the two like measurements per group. ratio is the median of the paired A/arm ratios. strict is the lower of that ratio and the minimum R/L/M/H median divided by the arm's median. relative divides the paired ratio by the best corresponding control ratio or one. ablations includes all other research variants as competitors, even the equal-code duplicate. Reported speedups are geometric means across complete per-device cases. No end-to-end speed is inferred.

In signed the speculative warp shuffles D/X and mask tables U/V/Y/Z were screened out. P/F alone with a static 64-slot CTA occasionally lost to 32 slots, which motivated the width choice per job. In zipped, grid49 and wide49 P/F use static 64 and G/K use dynamic 32/64 at the default decode step. C/D and Y/Z repeat those four choices with the alternate step. On SM86/89 the default is late, on SM120a it is mid. The second letter in every pair adds the packed index experiment. T is the proposed late dynamic kernel without the extra packed decoder. G on SM86/89 and Y on SM120a are its same-design ablations. Packed variants often eke out a further small gain. The candidate reuses the GateUp decoder to avoid maintaining a second implementation for that increment. See summary.md for the trade-off.
