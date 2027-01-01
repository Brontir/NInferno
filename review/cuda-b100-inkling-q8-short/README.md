# Short Q8 store projections on the Inkling 2 path

The first consumer is the common projection helper in models/inkling2/pass.cu. This evidence measures individual calls and short graphs. No served throughput is inferred from them. The generic scheduler still determines eligibility. No fitted cost, registry entry, fallback policy or older kernel changes.

## Reproduce

Use the reviewed checkout. Python 3.10+ and the standard library suffice for the local data checks.

    python3 verify.py > rebuilt.csv && cmp rebuilt.csv cells.csv
    python3 summary.py > stats.csv
    python3 variants.py > alternatives.csv
    python3 capture_compare.py > rebuilt_graph.csv && cmp rebuilt_graph.csv launches.csv
    python3 check.py /path/to/checkout

Stats are over cells, with one vote per GPU, T, matrix role and address count. The changed subset excludes eligible-looking dimensions left on the stock path. Read raw timings under samples/<kit>/<gpu>, plus the test and compiler logs. Each table carries individual controls, losses and the guard's no-op cases. The best existing control is the minimum measured time of A, L and the two 8-warp controls R and U for each cell. The 8-warp pair has a different FP32 addition order. same_gm uses only A and L. In those minima A includes the medians from the P and L pairs. paired_gm instead takes the median A/P from directly paired observations in each cell. Medians of the old and new times need not divide out to a geometric mean. W_over_P is time, so below one favours W. W differs from P in the threshold.

Extract each kit in a different empty directory. Example on an Ada board, replacing 89 by 86 on Ampere or 120a on Blackwell.

    mkdir final && tar -xzf kits/qguard2.tgz -C final
    (cd final && bash run.sh 89 9 68947 > run.csv 2> test.log)
    mkdir chain && tar -xzf kits/qchain.tgz -C chain
    (cd chain && bash run.sh 89 9 68731 > run.csv 2> test.log)
    mkdir hold && tar -xzf kits/qproof.tgz -C hold
    (cd hold && bash run.sh 89 9 68453 > run.csv 2> test.log)
    mkdir pilot && tar -xzf kits/qeight.tgz -C pilot
    (cd pilot && bash run.sh 89 7 68113 > run.csv 2> test.log)

Each includes its prediction, source and manifest. The public download reads only weight ranges and checks the digests. CUDA 12.8.93, relocatable device code on sm86/89. On sm120a use CUDA 13.4.59 with line info and whole-program compilation. Check the actual nvcc banner in test.log. An earlier host version may appear in version.log. This is a matching kernel compilation, not a Linux rebuild of the entire serving binary.

## Exact exposure

Unsloth Inkling-2-Mini-UD-IQ3_XXS.gguf revision 8078d149286eec7193795413b9e0643da6d11fa1. The first 11,979,968 bytes hash to c4a9706c9dc1a96b7626c5527b78d386feb2b6043e8a95c30e97c896db9d008e. Among the 24 layers, the header has type 8 on attn_k in 0–17, attn_v in 0–19 and attn_rel in 0,1,4,6,8–12,14–17. The source GGUF thus presents 51 of 72 possible projections, or 13 of 72 if only the 384 rows fit. These are counts of source tensors, before any converter changes or model-plan decisions. The exposed helper requires a RowSplit Q8_G32_FP16 bank and the executed schedule. A tensor of another type does not qualify just because its dimensions match.

The sliding layer issues K, V and relative projections back-to-back on the same normalized activation. The graph at phase 4 repeats this arrangement with separate outputs. Full-attention layers with distinct activations, the query, gate, attention, the rest of the model and the complete server loop are outside that timed graph. 1 copy reuses a single matrix address, 24 copies rotate 24 physical allocations in a single buffer containing repeated real weights. They are not 24 different layers. BF16 activations use seeded generated finite data. The graph timing of these kernels does not include planning or host dispatch.

The 4070 Ti graph check is separate. capture.cpp is a standalone modification of the workspace plan fixture, linked alongside the same model and operator objects as ninferno_inkling2_test. It describes a synthetic Inkling 2 Mini with Q8 matrices including all eligible K, V and relative projections. It captures the actual forward sequence without replay, enumerates kernel nodes and records the symbol, grid and block. The test aggregate uses 67c01e161 with the Inkling updates through gain and sink, including 2525, 2534, 2541, 2545, 2552, 2557, 2562, 2570 and Windows build adjustments. Capture a fresh graph for each model or update the baseline before drawing conclusions. A rebuild of the model target itself is necessary after the pass.cu change. before.csv is the baseline, full.csv admitted 64-block jobs and after.csv restricts to 60 SMs on this GPU. The verification counts the multiset of kernel names and dimensions, ignoring only the Inkling object's compiler-local suffix. It does not compare argument addresses or graph edges. The recorded count is for kernel nodes only. The invariant profile and normal T1 use other schedules there. The 48 relative changes per ordinary T3, T4 and T8 span two passes over the 24 synthetic layers. The synthetic directory covers more Q8 projections than the named GGUF.

## Alternatives and oracle

- qeight uses real block 9 and varied the signed byte extraction, row checks, loop unrolling and partial handoff. A is the ordinary RMMA, L its latency template. H and M only change the conversion, D addresses full rows directly, S and Y combine that with H and M respectively, W in this initial pilot only is deeper unrolling, P adds packed FP32 partials. The 3,072-row gate split was dropped after modest gains.
- qproof checks block 16, every T from 1 through 8 and off-shape controls. A and L use the original 16-way split. R and U use 8. This first check did not enable dependent launches on Blackwell.
- qchain reruns the final kernel and three-call phase with dependency-aware controls. A,L,R,U launch through the shipping PDL interface when available. Model-equivalent eligible jobs on other architectures use ordinary stream order. The original unguarded version exposed weak 64-block jobs on the smaller Blackwell. Keep that adverse evidence. Synthetic n in 128,512,1024 and K in 1024,2048,3072,4096 with T in 1,4,8 test the edges, plus untimed cases stepping across all permitted K. The unrestricted synthetic worst was 0.827x.
- qguard2 checks the shipped P condition and a two-CTA-per-SM W alternative on a fresh activation seed. The harness independently checks which function was actually captured. Phases 1/2/3 are relative/K/V. Five boards, 256 checks each, a complete record of stock calls on excluded dimensions. The architecture number alone never selects the new implementation.
- In the last three kits each arm is compared to A over alternating ABBA and BAAB order. Every event interval spans two complete 24-visit graphs, with variant order shuffled on each repetition. All timings are microseconds per visit. Independent baseline A and R CPU dots use raw signed bytes, original FP16 scales and represented BF16 inputs at visits 0 and 23 for every token and every 47th row. Compare at abs_error <= .001 + .0042 * abs(cpu_dot). All output bytes including guard words are checked against the baseline of the same split. U is checked against R. The other candidates use A. Chain output offsets are K then V then relative.

## Machine code

The new TU is isolated. The existing generic CUDA implementation is unchanged. For example, compile the new production object with the project target and compile the final main.cu with build.sh flags and -c. Run python3 sass.py 89 production.obj main.obj. The stored sass.csv uses Windows NVCC 13.4.59 for both translation units pre-link. All three pairs of instruction sequences, including padding, match. The new text occupies 6,144 bytes on sm86/89 and 7,552 bytes on sm120a. On sm120a four global weight/scale loads precede ACQBULK, with activation memory read after the wait. The checks do not assert identical register allocation across toolkit versions or device links.

## Small Blackwell follow-up

With the one-CTA condition on the 36-SM GPU, K and V are the stock kernels. Phase 4 is 0.968x if hot but 1.017x at 24 addresses, despite an isolated relative gain of 1.321x. A plausible explanation is the change in overlap on a warm dependency chain or competition for L2. This data does not establish a cause. Repeat with the same weights and graph, crossing a fixed address count (1, 4, 12, 24) with PDL on both arms versus regular launches on both. Hold token counts and the relative launch grid fixed. Inspect actual start/end intervals and L2 hit rate with identical profiling settings. A PDL-only loss would support overlap, one tracking the working set at fixed launch mode would support cache dependence. Include an A/A graph to measure the noise floor. Check a full pass before broadening the guard.
