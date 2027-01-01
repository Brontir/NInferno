# A cross-warp combine of expert outputs

The final patch is against 0610e00960f010cf2fc50bee7f644f5ae95dd694. The initial four packets used the combine kernel on 897e956df. The update between these commits only added Weight::peak to the included weight header. The launch, argument layout and device code of this operation were unchanged. The limit packet picks up the new header.

Read prediction.md, stripe.md and joined.md for the hypotheses before their respective tests. The full before and after results and negative controls are in results.md, with each individual comparison in cells.csv.

## Operation

The generic MoE planner makes a dense slot permutation over T times K assignments. In src/ops/moe/moe_route_short.cuh and moe_route.cuh every selected rank writes a slot number. The separate combine reads the BF16 matrix of expert outputs, the FP32 rank weights and the slot map. It adds shared and residual inputs when present. Its accumulator uses one FP32 FMA per rank in order and rounds once to BF16 at the output.

- At T1, #2140 already reads every physical result without waiting for slot numbers. One lane owns one column, with no barrier. Earlier work found that processing two tokens per lane was slower than a direct gather.
- At T2-4, each warp stages K rows of the physical expert matrix. They can come from different tokens. One block barrier makes a strip of 64 features from all T times K rows available. Then each warp looks up its own token by rank. All 32 lanes own pairs of output features. This keeps full warps and permits up to four independent token reductions. The barrier is unconditional on the active path. Partial strips never enter it.
- The limit is K from 9 to 16, H divisible by 64 and 2 times H times K at most 65,536 bytes per token. This is a measured working-set bound. The actual shared allocation is much smaller, at most 128 times T times K bytes. There is no device or model lookup. The argument bounds ensure 32-bit physical row offsets cannot overflow. The T1 offset guard stays in place. The code still waits for the producer before reading its result.
- Qwen3.8 Flash-Next uses a [Qwen4 hyper-connection trunk](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/812d96e10a0dd82b69d749e68693698cf6c36daa/config.json) with H2560, 512 experts and K10. See qwen4_forward in src/models/qwen3_5/execution/text.cpp, the Store path in ffn.cpp and the shared score in prepare.h. R8 Down cannot fuse this operation with the shared expert present. Its primary timing uses mode 1. Mode 3 tests the generic AddResidual alternative.
- Mistral 5 Nano uses H768 in the routed latent, K10 and mode 0. See shortcut_routed in src/models/nemotron_h/pass_nemochonk.cu and the projected-router proposal in docs/maintainer/kernel-proposals.md. A separate shared expert runs later. Only launches that do not fuse the combine into Down use this change.

## Scope of the evidence

GPU timings use generated activations, FP32 weights and valid shuffled slot permutations. They cover one complete combine call with the indicated model geometry and epilogue. No model file is needed. There is no end-to-end inference claim. The first run compares synchronous staging to both asynchronous widths. The next tries partial warps and packed arithmetic. The third brings the epilogue inputs forward, publishes a strip and tries a single BF16 lane. The fourth extends the synchronous exchange to all eight K values without imposing a size cutoff. The final run checks the production guard, every K at both edges of the 64 KiB limit and the same working widths under a new seed.

The initial four packets use the names test, warp, join and proof. The final packet is limit. The earlier attempts that failed before CUDA startup produced no results. Every successful case, including slower alternatives and bypasses, is included.

- Each timed cell is one GPU, T, H, K, mode and seed. Graphs repeat 24 calls to the same buffers per sample, following one warm-up graph. A shuffled order is followed by its reverse. A cycle averages both samples per arm. The best comparator is the lowest mean of stock, fixed8, pairs and early for that cycle. The warp packet omits fixed8. Gain is 100 times the median ratio minus 100. Table summaries report the median across cells and show the full range. The independent time medians need not divide to the paired gain.
- Stock is the existing generic mapping in the timed domain. Fixed8 uses the same eight-feature mapping at compile-time K. Pairs extends the existing K8 gather to fixed K. Early issues scalar row offsets first and overlaps weight reads with the expert loads. The latter three are experimental controls. The intermediate asynchronous and scalar experiments are reported separately. The fastest-control metric deliberately excludes in-development variants of the exchange itself.
- Modes 0 and 1 store the result, modes 2 and 3 add to the residual. Odd modes include a shared expert with a gate. Additional checks include ungated shared data, signed zeros, infinities, NaNs, reversed assignments and cancelling products. The final harness checks both output guards, direct execution and graph replay of every timed shape. Each supported and bypassed branch is checked at every launch. The test packet uses a host counter, a local CUDA error helper and throws if a dependent launch unexpectedly requests device-class discovery. The campaign measured regular stream launches. PDL overlap was outside the timing.
- The 800 untimed checks per GPU include H520 and H576, T1-5, K8-17 and eight epilogues or stress patterns. The reference there is the general gather even when another kernel is dispatched. Rerun test_moe_route in the linked project for independent host reference checks.

## Replay

From this directory use Python 3.10+ and its standard library.

~~~sh
sha256sum --quiet -c SHA256SUMS
python3 -B verify.py >replayed.csv
cmp cells.csv replayed.csv
python3 -B summary.py >replayed.md
cmp results.md replayed.md
python3 -B verify_source.py path/to/patched/NInferno
~~~

Only verify_source.py requires the checkout. The other scripts are offline. Each row of runs.json identifies packet, GPU, cycle count, seed and CUDA version. Each original run.csv and test.log is under samples. The eligible column in cells.csv always indicates what the final dispatch would admit. The unbounded proof tests the exchange on both sides. On the final limit packet, the joined arm executes the actual dispatcher including bypasses.

To rerun on Linux x86-64, use CUDA 12.8.93 for sm_86 or sm_89 and 13.4.59 for sm_120a. The optional pinned argument sets up the archived toolchain using the public wheel URLs and checksums in cuda134/pins.json. The launch scripts use C++20 with -O3, -DNDEBUG, -lineinfo, no fast math and relocatable device code except on the full SM12x build. Each invocation prints the new working directory.

~~~sh
bash reproduce.sh test 86 >test.csv 2>test.log
bash reproduce.sh warp 89 >warp.csv 2>warp.log
bash reproduce.sh join 120a pinned >join.csv 2>join.log
bash reproduce.sh proof 86 >proof.csv 2>proof.log
bash reproduce.sh limit 120a pinned >limit.csv 2>limit.log
~~~

On Windows, run from a Visual Studio x64 developer prompt with nvcc and cuobjdump in PATH. Use a checkout with the baseline commit and just this patch. Use CUDA 12.8.93 for the first command and 13.4.59 for the second.

~~~sh
python -B words.py path/to/NInferno 75 86 89
python -B words.py path/to/NInferno 120a 120f 121a
~~~

The 288 pre-link device text comparisons in windows.csv check all 28 prior kernels, including the T1 template under its new name, and the 12 stock and eight new combine entries against the limit packet in each build. This does not assume Windows and Linux generate the same device code.
