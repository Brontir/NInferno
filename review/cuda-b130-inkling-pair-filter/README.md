# Inkling 2 expert filter evidence

From the unpacked review packet use Python 3.11 or later. No weights are bundled. Each kit downloads one pinned 36,864 byte range of unsloth/Inkling-2-Mini-GGUF revision 8078d149286eec7193795413b9e0643da6d11fa1 and checks SHA-256. Other input tensors are synthetic.

    python3 verify.py > fresh.csv && cmp fresh.csv cells.csv
    python3 summary.py > fresh-stats.csv && cmp fresh-stats.csv stats.csv
    python3 check.py /path/to/branch
    (cd graph && python3 analyze.py edbefore.csv edafter.csv > measured.csv && cmp measured.csv edgraph.csv)
    mkdir fc2 && tar xzf kits/fc2.tgz -C fc2
    (cd fc2 && bash run.sh 86 13 76319 > run.csv 2> test.log)

Use 86 on Ampere and 89 on Ada with CUDA 12.8.93, or 120a on Blackwell with CUDA 13.4.59. The Blackwell tests use a compiler overlay logged in test.log. version.log describes the base image. The benchmark includes device linking on SM86/89. For the exploratory run use fc.tgz and 9 76309. SHA-256 sums in kits.csv cover the original uploaded kits. Local scratch path names in compiler logs have been redacted.

## Tested boundary

A is the current separate combine_pairs_kernel then conv_kernel on disjoint BF16 output and residual planes. Inputs are eight expert slots per row, positive normalized router coefficients and BF16 history, skip and expert outputs. fc compares B/C for 32/64 pairs, D/E for prefetched history and F/G for scalar channels on block 9. G edged out B in the aggregate (1.767x vs 1.764x) but had a lower minimum (1.550x vs 1.607x). fc2 uses the paired 32-lane design with a second short-ring barrier and an independent block 16. The reference selects the existing step size 1, 4 or 7 and uses the tiled 4-row implementation at T8. An SM120a dependent launch is used for the combine or fused kernel. Upstream Down is outside these measurements.

The grid is T1 to T8, batches 1, 2 and 4 where T times batch is at most 16. The driver spells the limit as 19. Its largest realized grid is 16. Modes 0 and 4 advance every row into full-history and four-row rings. Modes 1 to 3 mix accepted prefixes and rotate state locations, with mode 1 at batch 1 timing the zero-accepted case. Mode 4 only occurs in fc2. All modes compare complete output and ring allocations, including guards. Only mode 0, mode 4 and mode 1 at batch 1 contribute timing rows. References are GPU outputs, including both intermediate BF16 rounding points. There is no independent mathematical oracle here.

Each timed graph has 48 invocations of the operation, four warmup launches, three launches per CUDA event duration and randomized ABBA or BAAB pairs. Replays reuse buffers. cells.csv gives the medians of both arm times and the median of per-pair A/B ratios. stats.csv reports medians of the corresponding cell microseconds, the geometric mean of cell ratios, the minimum, the number reaching 1.05x, and median per-cell savings. These do not imply a measured server gain.

## Reaching the code

The microbench was recorded before #2597. check.py verifies the device code against ed4406f4e65e5543b89f468d46144db6d899b633 plus the branch. Some archival files such as after.cu show a prototype host wrapper. The benchmark launches the device code in unit.cuh. For the live wrapper build ninferno_moe_test and use NINFERNO_TEST_MOE_CASE="Inkling expert filter" with --part layers. That test poisons the temporary, checks it was untouched through T8 and checks materialization at T9 along with output and state. graph/fced-result.log contains the result from a separately linked Windows test using that case. The patch also updates the launch count assertion in the dense plan workspace test.

graph/capture.cpp adapts that workspace fixture to capture CUDA kernel nodes only. Link to the same model, core and operator libraries as the workspace test. Never execute these graphs. The fixture aliases a small allocation for graph construction. edbefore.csv and edafter.csv were captured on SM89 with updated #2597 Inkling and Q8 files over the same incremental build on both sides, including other independent operator changes. This is a differential launch-count check. The fixture omits the two head kernels and six round kernels at the reference width. The correction subtracts 48 kernel launches from the existing three planner bins. The absolute counts at other widths also reflect different projection routes. Volta and host offload were not captured.

## Local code generation check

sass.csv came from cuobjdump under Windows MSVC CUDA 13.4.59 using the build.sh architecture flags and standalone objects for the old and new inkling2.cu, baseline moe_route.cu and fc2/main.cu. The Windows build undefines a Windows SDK small macro unrelated to the selected combine. Run the following for each architecture or concatenate four-object groups on the same command line.

    python3 sass.py 86 old86.obj new86.obj route86.obj bench86.obj > code.csv

The tool compares instruction words including padding, and prints changed prior kernels and timed-vs-production mismatches. Compiler, toolkit and platform can affect code generation. Avoid comparing raw hashes across toolchains.
