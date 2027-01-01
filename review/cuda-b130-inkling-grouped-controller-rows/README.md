# Inkling 2 QKV controller Down

Base a441c49ca436cce2f08ec9bf0f207c0695065222. Extract into a clean directory, use Python 3.11+ and a CUDA compiler.

    python3 verify.py > fresh.csv && cmp fresh.csv cells.csv
    python3 summary.py > computed.csv && cmp computed.csv stats.csv
    python3 check.py /path/to/branch
    python3 metadata.py > model.csv && cmp model.csv tensors.csv
    mkdir dn4 && tar xzf kits/dn4.tgz -C dn4
    (cd dn4 && bash run.sh 86 7 76837 > run.csv 2> test.log)

metadata.py checks the SHA-256 of the GGUF header before parsing the tensor table. It accepts a local header path or successive raw header parts as arguments. With no arguments it downloads the first 11,979,968 bytes. The table contains 36 Q/K/V Down matrices in layers 6–17 of unsloth/Inkling-2-Mini-GGUF revision 8078d149286eec7193795413b9e0643da6d11fa1, all with K4608 and rank 64. Each CUDA kit fetches only the pinned projection weights it uses. It checks every digested range and requires the FP32 values to be finite and exactly representable in BF16. No weights are bundled.

On Linux use 86 on Ampere and 89 on Ada with CUDA 12.8.93, or 120a on Blackwell with CUDA 13.4.59. Builds use RDC on 86/89, full-target builds on 120a. The 120a test logs include the compiler overlay, the initial image version log predates it. The final Blackwell hosts reported P8 at 180 MHz before compilation. Those snapshots are not clocks measured during execution. Compare the paired runs on each device. Archive hashes are in kits.csv.

## Scope

src/convert/gguf_model.cpp maps these published FP32 source tensors to the controller parameters in src/convert/inkling2.cpp. Matrix defaults to BF16, and the model has three loop passes, 12 core layers and hidden size 2304. src/models/inkling2/pass.cu can group Q/K/V on the second and third passes after the messages arrive. The fourth FFN controller belongs to a later step. The grouped call requires three BF16 A16-only projections, equal supported nonclustered one-tile RMMA plans and T1–8. The actual K-warp count remains the planner's choice. Invariant routes use eight K warps. Other profiles, especially clustered plans, can bypass the entire path. The Q8 controller census fixture exercises a different layout. These benchmarks run the applicable schedules directly. They do not measure host selection, conversion, whole-model execution or the actual mixture of routes.

The active guard uses only width and rank. Every other shape still gets the original grouped kernel. The supported width has 144 whole 32-element K tiles. A split into eight or sixteen warps gives exactly 18 or nine steps per warp. Keep the low half of m16n8, feed zeros to its unused half, retain the first two accumulator components, reduce the partials in increasing warp order and store the rounded BF16 vectors. Doubling the CTA count doubles activation requests and halves weights per CTA. Small devices need not benefit as much.

## Controls

- dn1, seed 76711, block 16, T1, 3, 4 and 8. A shipping grouped grid. H dynamic half tile. P also packs the partials into float2. F fixes K and unrolls the full loop. Q and R try four rows, W and L stage three consecutive fragments. The narrowest variants had regressions with few SMs.
- dn2, seed 76767, block 9 and all T1 through T8. A original. B intermediate band with the warp-dependent loop bound. H dynamic grouped half tile. C full tile with the fixed width. F the pilot float2 band. This implementation drifted by eight instructions on SM86 in the original fallback. Hence the final repeat below.
- dn4, seed 76837, same block 9 with independent generated activations. B is production, using exact trip counts and the established scalar shared-partial layout. C also has exact trip counts. F, H and A as above. F is a monitor for dropping the separate float2 reduction from the pilot. Tests compare against the original grouped launcher on the same reduction order. The new fallback has identical instruction words.

Kind 1 uses one address bank, kind 24 rotates 24 separate addresses carrying copies of the same layer. Each visit uses its own generated BF16 inputs and output planes. Kind 124 also executes the real two-warp grouped gain and forget expansion with six real matrices after the Down grid. This chain covers T1, 3, 4, 8 only. The graph contains 24 visits. Timing uses four launches of the graph per reading, with two readings per arm in randomized ABBA or BAAB order. Each cell reports medians of the seven means per arm and the median of seven paired ratios. Group times are medians, group ratios geometric means. The time saved is the median of per-cell differences and can differ from subtracting the medians.

summary.py records the comparisons best_AH, best_AHC and best_AHCF. For these indirect checks divide B's A-relative ratio by the strongest control ratio per cell, including A itself. pilot_F compares B/F in the same normalization. The best_old rows compare each B timing to the lower old time across the two K partitions, and best_both compares the lower old and lower new times. These last two controls use absolute medians measured in different runs and permit different floating-point orders. They are context for interpreting speed, never an accuracy oracle or a rule for choosing the partition.

The final and intermediate kits check all BF16 outputs against A, including tail poison. Sampled host FP64 dot checks cover three rows of all projections and tokens for visits 0, 7, 14 and 21. The chain also checks every expanded BF16 value. Eighteen route tests inspect CUDA graph symbols, grid and block dimensions, and result bytes for three widths times three ranks times two K splits. The direct cases use production launchers. The edge cases feed generated constant inputs and reinterpret the real matrix storage for bounds tests only.

sass.csv came from cuobjdump on Windows MSVC CUDA 13.4.59 standalone objects with the architecture settings in build.sh. Compile the stock and patched src/ops/inkling2/control_down.cu and dn4/main.cu and run

    python3 sass.py 86 old86.obj new86.obj bench86.obj 89 old89.obj new89.obj bench89.obj 120 old120.obj new120.obj bench120.obj > code.csv

The script compares padded instruction words across all eight previous entry points. It removes the fallback's new boolean suffix for the name comparison. The old grouped kernel appears in namespace old in the harness, while the production launcher and all consumer kernels are incorporated directly. check.py validates both. Compiler toolkits can affect hashes.
