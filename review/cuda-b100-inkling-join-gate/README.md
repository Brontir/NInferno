# Join the split attention result and its sigmoid gate

Base 1bf0bcb3b77d16a51881295dd3e3df34e5a9bb14. The Inkling 2 pass reads a BF16 context before the output projection. With D128 and more than one key split, a lane of the 32-thread wide join computes four channels. F converts each result to BF16 at the existing boundary, applies the FP32 expf sigmoid multiply to the rounded value, and rounds again. The same warp writes the final BF16 output. The 15 split specializations accept an optional gate argument. No additional specialization, lookup table, memory allocation or GPU-specific selection is introduced.

Without a gate the same kernel returns the rounded context. The pass uses this path with an observer and still calls the separate gate after the observation. Single-split, narrow and prompt calls keep the separate gate. The aligned 256-thread gate's programmatic launch trigger moves to the join when the gate is supplied. The following projection and any overlap with it are outside these tests.

## Reproduce

From the extracted evidence directory, with a checkout containing this change and its base, Python 3 and a CUDA toolkit for the board, run

    python3 source.py /path/to/this/pr
    python3 verify.py > fresh.csv
    diff -u cells.csv fresh.csv
    mkdir fresh
    tar -xf kits/join2.tgz -C fresh
    cd fresh
    bash run.sh 89 9 65531 > run.csv 2> test.log

For the initial screen use join1.tgz and 7 samples with seed 65411 instead. Use 86, 89 or 120a as appropriate. The runs used CUDA 12.8.93 with RDC on 86/89, CUDA 13.4.59 with line info and no RDC on 120a. When the image supplied a different compiler, use the actual nvcc version reported in test.log. GPU clocks were not locked. The kit downloads exactly 128 KiB per test from two range-checked and SHA-256-pinned public GGUF tensors. It contains no checkpoint data.

## Controls and cases

- Real FP32 [16,1024] relative-position biases come from Inkling 2 Mini UD-IQ3_XXS, revision 8078d149286eec7193795413b9e0643da6d11fa1. Pilot blocks 14 and 17, held-out blocks 18 and 23. The first of each pair uses a 1024-token window. The second covers full attention. Q, relative vectors, K, V, sink and gate are generated BF16 values. Tests use 24 query heads, 8 KV heads and 128 channels per head.
- A uses the original coalesced wide join and a separate aligned x8 sigmoid gate with 256 threads. S tests a 128-thread gate. E calculates sigmoid factors early. F applies them at the end. S and E are pilot alternatives only. F beat both on aggregate on all three pilot boards. Normal split counts follow actual SM counts. The invariant mode takes 16 splits. At a single split both sides still use the separate gate.
- Phase 0 captures just the join and gate. The pilot reuses one live set of partials, the follow-up rotates across 24 copies per graph. Phase 1 includes the attention kernel and rotates K/V images before the join and gate. Phase 2 compares an unmodified join alone (U) to a join with a null gate (O), which preserves support for direct context readers. This is a separate control for which some slowdowns are visible. Output, sink and gate storage is reused across each graph.
- Each event times three graph replays. The ABBA/BAAB legs alternate and the reported per-cell speedup is the median of the paired ratios. Each side's time is the median of its own per-pair averages. Aggregate with geometric means. In cells.csv the phase field corresponds to chain in run.csv, and fixed=0 means normal split selection. Include every row with splits>1 for the eligible aggregate. The time bounds exclude allocations, host scheduling, graph capture, model loading and downstream projection. They do not measure end-to-end throughput.

## Correctness

The pilot compares all output and partial bytes for every arm against A. The follow-up compares F against A, and the ungated control O against U. Each case samples 128 values in a random query head of the final column against an independent FP64 calculation including the gate. All split counts 1–16 and both contiguous ring and paged storage are covered, including empty splits. The follow-up probes the first column and column 64 in a longer call. The actual reuse of the scratch slab across invariant chunks is exercised by the repository test, not the standalone timing harness.

The standalone follow-up includes the production attention kernel, both join kernels and both launch_attention functions. It shares the unchanged attention producer between sides. For isolated timing it extracts the suffix of each launcher. The harness supplies a standalone invariant flag, the aligned x8 gate launch, and an error-check macro. For timed cases it checks the production split rule, graph entry pointers, block and grid properties. The repository test separately checks the public op against the unfused calls with and without invariant routes, including prompt and non-D128 fallbacks. The public gate input must be a separate contiguous BF16 tensor with the output shape.

## Static audit

The full Inkling 2 CUDA operator was compiled locally with MSVC and nvcc 13.4.59 for sm_86 and sm_89 with RDC, and sm_120a without RDC, with line info on the latter. To compare disassembly of full before/after objects, run

    python3 join_sass.py 86 old86.obj new86.obj 89 old89.obj new89.obj 120a old120.obj new120.obj > join_sass.csv

The script hashes the two 64-bit instruction words for each disassembled padded slot. CUDA runtime support functions are excluded. On each architecture all 47 kernels outside the 15 targeted wide joins match down to these words. The new code adds 2,720 padded instruction slots per 86/89 object (43,520 bytes) and 3,920 on 120a (62,720 bytes). These are local object comparisons before final executable linking. They do not imply identical register allocation or timing across compilers.
