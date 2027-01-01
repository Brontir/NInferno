# Paired short FFN controller

The change stacks on #2570 at 4c66e6cdff7545d09d6ae6a200b09aeb1d6c047f.
All arithmetic comparisons use the existing order with two explicit BF16 roundings before tanh.
These tests measure CUDA graph segments. They do not measure chat speed.

## Audit without a GPU

Run in the directory containing this file with Python 3.11+ and assertions enabled.

    python3 verify.py > verified.csv
    cmp cells.csv verified.csv
    python3 summary.py > computed.csv
    cmp stats.csv computed.csv
    python3 capture.py > checked.csv
    cmp launches.csv checked.csv
    python3 check.py /path/to/this/pr/checkout

verify.py validates the kit digests, pinned layers, completion markers, arm matrices and seeds.
Each cell uses the median of per-repetition averages for each arm and the median of paired ratios.
summary.py compares against the fastest alternative time per cell across A and the controls S, U, V.
For this conservative comparison A times from the S/U/V pairs are also eligible.
Geometric means weight cells equally. In stats.csv zeros in wk or copies mean pooled.
P and Q are experimental alternatives. They never enter each other's denominators.

## Reproduce the GPU runs

Extract into separate directories. Requires Linux, NVIDIA CUDA, Python and public HTTPS.
No credentials or saved weights are needed. Both kits request four small SHA-checked ranges.
Use 86 on Ampere, 89 on Ada, and 120a on Blackwell.
Runs used NVCC 12.8.93 with RDC on 86/89 or 13.4.59 on 120a in whole-program mode.
For the latter use the compiler reported in test.log rather than a default image version.

    mkdir pilot confirm
    tar -C pilot -xzf kits/ffc.tgz
    tar -C confirm -xzf kits/ffch2.tgz
    (cd pilot && bash run.sh 86 7 69501 > run.csv 2> test.log)
    (cd confirm && bash run.sh 86 9 69597 > run.csv 2> test.log)

The pilot uses layer 9, T1, 3, 4 and 8, projection through RMS and ordinary launches.
P uses four warps and Q two. P won 120/120 cases by at least 5%, Q 119/120.
The confirmation uses layer 16 and T1 through 8. P alone was retained.
On Blackwell the confirmation also uses the production dependent launch option where applicable.
Both use H2304, K64 and WK1, WK2 and WK4.
WK1 continues the second K32 slice into the first accumulator. WK2 adds two independent
accumulators. WK4 also preserves two zero contributions. Comparisons are within each WK.
The generated inputs and one or twelve physical copies of one layer model two cache regimes.
They do not represent twelve distinct measured layers.

- A uses the existing paired RegisterMma projection and original pointwise control.
- S replaces only the projection with a four-row-warp pair derived from the #2570 projection.
- V and U respectively use A and S projections followed by forced combined control and RMS.
- P computes both projections and applies the control in the same CTA.
- Phase 0 ends at the updated state. Phase 1 includes the following RMS. Phase 2 also
  includes the two-input normalization and K4608 to N64 real Down projection before phase 1.
  Phase 2 uses 12 physical copies. It uses 8 Down K warps with WK1 and 16 otherwise.

Each event interval covers two replays of a 24-visit graph. A and each alternative run
in ABBA or BAAB order with shuffled alternatives. Times are microseconds per visit.
The holdout checks full-buffer bytes against A, guards, launch counts and a sampled FP64
reference of the two baseline coefficients on the last visit, every seventh output.
Additional untimed checks use widths 1024 through 4096 every 128 at T1, 8.
A first holdout kit ffch stopped in its untimed checks with status 8 before recording a timing.
Its baseline pointwise grid used floor division, missing 128 values at H1152 T1.
ffch2 uses ceiling division. H2304 in the pilot was already divisible by 256.
The original ffch kit and failures remain here for inspection.

## Model and graph reach

Save bytes 0 through 11979967 inclusive of the [pinned GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/8078d149286eec7193795413b9e0643da6d11fa1/Inkling-2-Mini-UD-IQ3_XXS.gguf) as header.bin.

    python3 metadata.py header.bin > table.csv
    cmp ctrl_tensors.csv table.csv

The header identifies all 12 core layers, 6 through 17, with 4608 to 64 Down and two
64 to 2304 coefficient projections in FP32 storage. All four tensors in each timed layer
round-trip through BF16 exactly. The other layers were inspected for geometry and type only.
The Inkling 2 converter groups gain with forget. The planner packs compatible direct BF16
projections and the loader checks for a common parent. Separate allocations fall back.
The ordinary all-Q8 synthetic fixture cannot establish that this BF16 path is reached.

capture.cpp gives the FFN controller the packed BF16 layouts of this model. separate.cpp
keeps the same shapes and separate allocations. The rest of the model uses synthetic
weights. They are model-pass fixtures for the engine test link environment. Capture on
RTX 4070 Ti read kernel names and launch geometry without replay. The combined build had
#2525, #2534, #2541, #2545, #2552, #2557, #2562, #2570 and the contemporaneous sink,
narrow Q8 and depth mix changes on both sides. Compare the raw before/after CSVs with
capture.py. It removes an object discriminator on local symbols of the Inkling TU only.
The CSV totals refer to kernel nodes. The packed route removes 24 expansion and 24 control
calls and adds 24 fused calls. WK4 was selected by default and WK1 for invariant mode.
No other kernel launch multisets changed. The separate route is unchanged throughout.

## Compiled implementation

check.py verifies the launch, kernel and inlined helper against the timed headers.
The production refactor shares expand_mma between expand_six and the new update.
One unused weight metadata pointer (peak) in the harness tree is absent from the base.
No Weight is passed to the device by the harness. ControlUpdate is identical.

sass.csv compares pre-link SM code in control_down.cu before and after the patch and
down.cu in the ffch2 kit. The local audit used NVCC 13.4.59 on Windows. Compile each TU
with the matching build.sh architecture flags, the appropriate include tree and -c.
The command accepts groups of architecture, base, candidate and harness objects.

    python3 sass.py 86 base86.obj new86.obj timed86.obj 89 base89.obj new89.obj timed89.obj 120a base120.obj new120.obj timed120.obj > audit.csv

All five older functions were identical on each target. All new functions matched the
harness. This audit applies to the compiler used for the local object comparison.
