# Narrow Inkling 2 sink projection

## Reproduce

Run from the evidence directory on Linux. Shell scripts take a CUDA architecture, a repetition count and a seed. Use 86, 89 or 120a. Runs here used CUDA 12.8.93 with RDC on 86 and 89, CUDA 13.4.59 with architecture-specific code on 120a. On 120a use the verified compiler in test.log. The base image's version.log can differ. The measurements have no GPU clock lock. Startup clock samples can be idle.

    python3 verify.py > fresh.csv
    cmp cells.csv fresh.csv
    python3 summary.py --all
    python3 check.py /path/to/PR-checkout
    python3 capture_compare.py > compare.csv
    cmp launches.csv compare.csv
    sm=86
    mkdir sink sink2
    tar xzf kits/sink.tgz -C sink
    tar xzf kits/sink2.tgz -C sink2
    (cd sink && bash run.sh "$sm" 7 67613 > run.csv 2> test.log)
    (cd sink2 && bash run.sh "$sm" 9 67853 > run.csv 2> test.log)

Each script fetches one BF16 matrix, exactly 110,592 bytes, from Inkling-2-Mini-UD-IQ3_XXS.gguf revision 8078d149286eec7193795413b9e0643da6d11fa1 and verifies its SHA-256. No model bytes are included. Each block contains a 24 by 2304 BF16 sink matrix. The inputs are generated, using distinct seeds between phases.

## Timing controls

For both kits A is the ordinary generic RMMA projection with one output segment. L forces its latency template for an additional control. Both use the same K partition as D. The candidate D uses eight rows per block, two-step unroll and dynamic K.

- sink is the exploratory screen with block 9 and T1/3/4/8. H unrolls four steps. F uses a fixed K2304 loop. P packs the handoff within that fixed-width variant, T also transposes the product. Q and X test four or two live rows on that fixed K, V transposes four rows. The specialized V variant is faster at some points, especially at WK8. D keeps the original operands and one dynamic implementation for the whole width range.
- sink2 uses independent block 18 and all T1 through T8. D calls the proposed launch_sink. The graph check verifies the concrete symbol and N/8 blocks of 32 times WK threads on each of 48 visits. R and U time the generic non-latency and latency templates with the opposite WK. They give a more conservative timing comparison. The other WK changes the FP32 addition order and is never substituted by the PR.
- One physical weight address is reused or 24 copies of the same matrix rotate over 48 visits. These are isolated projection calls with no other layer traffic. The one-address runs have high cache reuse. Replicating a matrix does not imply a cold cache.
- Additional timing cases use generated data with N8/24/64, K1024/1344/2048/3072/4096 and T1/4/8. Untimed checks cover every K1024 through K4096 with stride 32, cycling T1–8 and N8–64 in steps of eight.
- A and R are independently checked against FP64 dots on the represented BF16 inputs at the first and last visits of each shape for every output and token. Tolerance is 0.001 + 0.0042 times the absolute reference. All outputs and guard bytes must match A for the same-order controls and candidate. U is checked against R.
- Each event averages two graphs of 48 visits. The kit shuffles the arm order and alternates ABBA and BAAB. cells.csv contains median microseconds and paired speed ratios. summary.py reports median times and geometric mean speedups over cells. The same-order ratio uses the shortest A or L median against D. The unrestricted ratio includes R and U as additional controls in the holdout. The physical unit is one projection.

## Integration and binary check

check.py verifies bundled production headers against b42c20b54 and a PR checkout. Space splitting in the proposed kernel header permits the formatting-only line wrap in the launch_sink parameter list. CUDA contents and launch arguments are unchanged. The kernel is isolated in a new translation unit, and the generic RMMA code is unchanged.

Compile the branch sink.cu and the holdout main.cu with the same -c settings as the kit build. For the production object add the checkout's include and src directories. The included local Windows object comparison used MSVC with /Zc:preprocessor and nvcc 13.4.59. sass.py compares all padded instruction words reported by cuobjdump --dump-sass before linking. The recorded values are specific to those builds. This is separate from Linux GPU timing.

    python3 sass.py 86 obj86.obj wrap86.obj 89 obj89.obj wrap89.obj 120a obj120.obj wrap120.obj

capture.cpp derives from the existing plan workspace test. It builds a synthetic Inkling 2 Mini model description using Q8 for the other projections and BF16 for the sink as in the actual file. It captures the model forward pass in both activation profiles, without the head, sampler or any graph replay. Use the same includes and compile definitions as the plan workspace target, and link ninferno_inkling2 plus the op test libraries, ninferno_model_common and ninferno_artifact. The buffers are placeholders. Never replay these captures. Redirect stdout to before.csv and after.csv, then run capture_compare.py. The check compares a multiset of kernel names and launch geometry. It strips one generated object discriminator on anonymous Inkling symbols. It does not check graph edges or model outputs.

The local SM89 before and after used the integration tree with Inkling work from #2525, #2534, #2541, #2545, #2552, #2557 and #2562. #2570 was also present on the after side, where this fixture's Q8 controller weights decline that BF16 route. Temporary Gemma Windows compile workarounds were present. Other checkouts can have different full graph counts. In this capture the other kernel multisets were identical. The projected path replaced 48 old calls in each of eight cases. The in-tree op test forces the invariant class and verifies both real engagement and rejection paths.
