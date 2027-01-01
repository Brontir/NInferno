# Inkling 2 controller expansion, K64

The measured unit starts at the three low-rank vectors or at their three Down projections. It ends at six BF16 outputs. Activations are generated, using independent seeds for the two experiments. Model-scale throughput and uncaptured host planning are outside the measurement.

## Reproduction

From this directory on Linux run the following, changing sm to 89 or 120a as required. Use the same toolkit generation for comparison. Runs here used 12.8.93 with RDC on 86 and 89 and 13.4.59 with architecture-specific code and no RDC on 120a. The raw test logs contain the compiler and device reports. On 120a the original container version in version.log can differ from the actual compiler in test.log. GPU clocks are unconstrained and startup readings can be idle.

    python3 verify.py > fresh.csv
    cmp cells.csv fresh.csv
    python3 summary.py --all
    python3 check.py /path/to/PR-checkout
    sm=86
    mkdir gain gsix
    tar xzf kits/gain.tgz -C gain
    tar xzf kits/gsix.tgz -C gsix
    (cd gain && bash run.sh "$sm" 7 66917 > run.csv 2> test.log)
    (cd gsix && bash run.sh "$sm" 9 67013 > run.csv 2> test.log)

Each script fetches bounded public ranges of Inkling-2-Mini-UD-IQ3_XXS.gguf from revision 8078d149286eec7193795413b9e0643da6d11fa1 and verifies SHA-256. No model bytes are included here. This checkpoint stores all the sampled matrices as FP32 with exactly representable BF16 values. Both kits reject any nonfinite or inexact conversion.

## Experiment design

- gain is an exploratory screen on block 16, T1/3/4/8, one hot copy or 24 copies of the six expansion matrices at distinct addresses. Every copy has the same weights. A/B/C[/D] are three packed pairs using generic BF16 store. Their row warp counts are 4/1/2/8 for WK1, and 1/2/4 for WK2 and WK4. Some are experiment-only templates. S launches three compact grids. W/X/Y/Z use one grid of six planes and 1/2/4/8 row warps. Y gave a single geometry across split classes. We did not add per-device or per-shape width selection.
- gsix is a held-out check on block 9 and all T1 through T8. A is the existing three paired projections, with the original two output segments in each. For WK1/2/4 use the one-tile RMMA schedules 3/2/0 respectively. B runs 4/5/1 respectively. C additionally runs 19 for the WK4 group. The WK8 and WK16 controls perform extra zero adds with this K. These alternative schedules are timing controls only. They are never substituted by the PR. S keeps three separate compact grids. Y calls the proposed launch_control_expand from its own production translation unit. The graph check verifies 24 occurrences of its concrete kernel symbol and grid H/64 by 1 by 6 with 128 threads. Guards, parent alias, host launch checks and graph integration have separate in-tree tests.
- Phase 0 uses one or 12 physical addresses per matrix in the holdout. Phase 1 adds the same existing launch_control_down on both sides, using three more real matrices. Its K-warp count is 8 when expansion uses WK1, otherwise 16. These are forced arithmetic classes to test the mechanism. Model engagement depends on actual selector answers. The 12-address test replicates one layer and rotates it twice. It does not model all other model traffic or prove a cold cache.
- H1024, 2048, 3072 and 4096 at T1/4/8 are additional generated stress cases without model weights. All other non-2304 widths in H1024 through 4096 in steps of 128 are also checked at T1 and T8 without timing.
- The six output buffers and their before/after guards are compared byte for byte with A on every visit. Phase 1 additionally compares every low-rank vector with A. For the first visit a separate FP64 dot checks every seventh output row on each token and plane against the represented inputs with tolerance 0.0005 + 0.0042 times the absolute reference. For phase 1 this uses the observed BF16 low-rank input. It checks expansion arithmetic and does not independently validate the Down dot.
- Each event averages two graph executions of 24 visits. The kit shuffles the arms per repetition, alternates ABBA/BAAB and records A in a0/a1 whichever runs first. cells.csv contains the median of each arm and the median of paired speed ratios. summary.py reports median microseconds across cells, geometric means of paired speed ratios, and the fastest generic control per cell by taking the smallest A, B, C or D median divided by the Y median. S:Y separately tests how much the unified launch saves beyond specialization. Speedup ratios from different columns need not equal ratios of the displayed medians.

## Code identity

check.py compares the exact measured files with a checkout of this PR, and stock headers against the pilot and confirmation bases. The branch predates the addition of Weight::peak in #2522. The newer stock weight.h in gsix is the only expected header difference on that stack. No Weight object crosses a launch boundary here. The local object comparison checks the original and updated include sets separately.

For sass.csv compile control_down.cu from the parent and proposed commits with the confirmation headers, down.cu in gsix, and the proposed CUDA TU with the original stack's headers. Use the same -c flags as build.sh for each, without linking. The recorded objects were produced with MSVC, nvcc 13.4.59, and /Zc:preprocessor. The instruction digests include both 64-bit words and padding in every cuobjdump --dump-sass instruction line. These are local object comparisons before linking. They make no claim of cross-toolkit binary identity.

    python3 sass.py 86 old86.obj new86.obj wrap86.obj stack86.obj 89 old89.obj new89.obj wrap89.obj stack89.obj 120a old120.obj new120.obj wrap120.obj stack120.obj

The two existing Down kernels keep their SASS on all three targets. The three expansion kernels add 5,760 bytes on SM86 and SM89 and 5,120 on SM120a. The measured TU and proposed TU have identical instructions for all five symbols per target.
