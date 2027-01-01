# Inkling 2 controller Down, CUDA reproducer

## Reproduce

From the extracted evidence directory, run the following. All input is public, raw weights are not bundled. The script needs Python 3, nvcc, a compatible C++20 host compiler and a GPU. Pick 86 on Ampere, 89 on Ada or 120a on Blackwell. Use a fresh directory per kit.

    python3 verify.py > regenerated.csv
    cmp cells.csv regenerated.csv
    python3 summary.py
    python3 source.py /path/to/PR-checkout
    mkdir release
    tar -xf kits/ctrl3.tgz -C release
    (cd release && bash run.sh 89 9 65921 > run.csv 2> test.log)
    tail release/test.log

source.py checks the exact new header and compilation unit and the generic headers, including the stock base in git. It also checks the two CUDA entry points against the pilot and looks for the launch guard. Both the isolated production object and the benchmark object compile the proposed .cu. down.cu in the benchmark adds a function returning the kernel address. The driver supplies cuda_check and verifies CUDA graph node counts, symbols and geometry for all timed Down grids. The benchmark selects the two supported reductions explicitly. For the actual model dispatch run the repository's ninferno_inkling2_test target. controller_down_case requires acceptance under ScopedInvariantRoutes with native BF16 tensor cores up through T8, exercises a partial final warp set, refuses overlapping storage, misalignment, short payloads and T9, and compares all three output planes with linear.

## Inputs and measurements

Pinned unsloth Inkling-2-Mini-UD-IQ3_XXS GGUF at 8078d149286eec7193795413b9e0643da6d11fa1. Each kit has manifest.json and fetch_public.py, which requests just the required ranges and verifies the hashes. All tested controller weights are F32 words exactly representable in BF16. The timed grid has N64, K4608, T1 through T8. Synthetic BF16 activations, three distinct inputs and outputs, a single bank or 24 copies of one layer's weights at distinct addresses. Graphs represent 24 message visits. Separate addresses test the memory footprint but do not reproduce the model's intervening layers or the actual activation distribution.

Each sample is two measurements of the old arm and two of a candidate with alternating ABBA and BAAB order. Each measurement averages two CUDA Graph executions and divides the time by the number of visits. cells.csv gives the two medians in microseconds per visit and the median of paired old/new ratios per cell. summary.py reports geometric means and per-cell minima using the rounded cells. For comparisons between candidates within one kit, divide their ratios against the same A, picking the larger of 1 and all other controls per cell. This normalized comparison is indirect. The launch guard, actual host planner, graph construction, conversion, GPU transfers and model time are outside the timings.

| Kit | Repetitions | Seed | Contents |
| --- | ---: | ---: | --- |
| ctrl1 | 7 | 65711 | Failed initial attempt, no timing rows. Stock output mismatched the CPU reference on all four devices. |
| ctrl1sync | 7 | 65711 | Layer 9. A stock RMMA. W force-inlined wrapper. S three single-projection grids using smaller argument packets. G three planes in one grid using the general body. |
| ctrl2sync | 9 | 65773 | New layer 16. A, G, D direct one-tile kernel, R reordering alone in phase 1. |
| ctrl3 | 9 | 65921 | New seed on layer 16. A and D as separate CUDA translation units. Additional correctness cases N32–128 and K2048–8192 including partial warp sets. |

The initial driver let a nonblocking CUDA stream consume pageable input uploads issued on the default stream without an explicit wait. The retry synchronizes and compares the inputs before the first launch. The logs are consistent with an upload race, but do not establish the failure mechanism independently. The failed source and logs are included for audit. Use the synchronized drivers to reproduce.

Phase 0 covers the Down launches. Phase 1 includes all three paired gain/forget expansions as implemented by the existing two-segment BF16 RMMA. A has Down, expansion, Down, expansion, Down, expansion. R moves the three Down launches together before the expansions. D and G execute one grouped Down grid followed by three paired expansion grids. The WK8 split uses w4x1 for the expansion, the WK16 experiment uses w1x4. Phase 1 in the direct pilot uses T1,3,4,8. The release covers all eight widths. All comparisons include byte equality on the Down outputs and guards, and on the six expansion outputs when present. CPU FP64 dot checks sample three rows per token and projection from the first visit before requiring full GPU bit equality.

## Reach and limits

The controller Down path is active for 12 core layers on each of passes 2 and 3. It saves up to 48 kernel submissions for 24 qualifying QKV messages. The fourth, FFN, message runs later and remains separate. Compressed controller matrices, other layouts, unsupported tiles, clusters and T above eight keep their prior launch path. Invariant routes choose the one-tile split with eight K warps. Other profiles require all three actual selected results to agree. A cluster choice can exclude the entire change under normal routes on Blackwell. Testing both splits on a GPU does not establish how frequently either will be selected. The checked-in product launch census exercises Q8_G32_FP16 controls, not this BF16 projection. Its row is unchanged. No throughput claim for the model.

## Compiler and resource checks

The CUDA 12.8.93 builds for sm_86 and sm_89 enable RDC. The sm_120a builds use 13.4.59 with line info and no RDC. On systems with an overridden compiler, test.log shows the actual build version even if version.log describes a different default installation. The reported initial clocks of RTX 5070 Ti were around 1.34 GHz. Do not compare absolute timings across machines as a ranking of GPUs.

sass.csv compares the production CUDA object with the benchmark CUDA object before linking under Windows nvcc 13.4.59. Both entries have identical padded instruction words on 86, 89 and 120a. This does not imply equality across compiler versions. To reproduce, compile the CUDA source alone, then down.cu from the release kit with -c and the same include paths and compilation flags from build.sh. Run the command below on both objects in order.

    python3 sasstest.py 86 prod86.o wrapped86.o 89 prod89.o wrapped89.o 120a prod120.o wrapped120.o

The extra two kernel entries total 8,960 bytes on SM86/89 or 9,216 on SM120a in that build. The separate TU includes the existing generic headers, so ptxas also reports about 33 KiB of global data before linking. There is no new workspace. The WK8 and WK16 blocks hold 3,584 and 7,680 bytes of shared partials. The original generic CUDA source is untouched.
