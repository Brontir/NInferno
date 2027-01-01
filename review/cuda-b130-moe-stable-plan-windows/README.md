Run python3 verify.py here to validate the archived data and reproduce cells.csv.
Extract replay.tgz and copy kits/ beside its contents for the original file layout. The following
instructions refer to the extracted files.

# Bounded stable expert planning

Target commit 8262b9515187c04c4fb8561dda97b6f4ec3fc5b7 and unchanged affected sources at a441c49ca. The packet retains the source-only discovery kits and production replay. No model downloads are required. The planner consumes selected expert IDs, a slot count, and a job width. It never reads weights, activations or scores.

## Reproduce

From the extracted packet with Python 3 and GNU coreutils, rebuild and compare all derived data offline.

    sha256sum --quiet -c files.sha256
    python3 verify.py > rebuilt.csv
    cmp cells.csv rebuilt.csv

For the production replay use a fresh directory, a CUDA toolkit with nvcc and a matching card. The architecture argument is 86, 89 or 120a. Builds follow project RDC settings for this translation unit. Use the same command with the other kits and seeds below to repeat the discovery.

    mkdir run
    tar xzf kits/proof57.tgz -C run
    (cd run && bash run.sh 86 8 58337 >run.csv 2>test.log)

## Production exposure and correctness

In moe.cpp the standalone planner runs after launch_select for calls beyond the fused short path and for pre-routed experts which still need a plan. The latency here covers that single operation. Inputs are synthetic IDs in real expert-count and top-k geometries. The grouped projections, scoring, routing probability normalization, token sampling and inference loop are outside the timing.

For a CTA at index b, let S be its middle warps' total assignment capacity. The window is [bS, min((b+1)S,A)). The lower quarter of the counter rows counts all assignments before the window, the middle half counts exactly its own warps in order, and the upper quarter counts the suffix. This partitions the histogram, so the original scan gives every expert the same count and every middle warp the same exclusive global starting slot as a stable CPU grouping. The ordinary per-warp 32-lane assignment loop is unchanged. The outside warps have empty ranges for that loop. Each assignment and each physical slot has one writer. Jobs and zero tickets are written only by CTA zero. The plan has no inter-CTA waits or global atomics.

An admission threshold of eight 256-assignment windows avoids tiny grids. The 16-warp CTA handles up to 512 experts and asks for at most 36 KiB. At 8,192 assignments the narrow grid reaches 32 windows. For 256 or fewer experts a 32-warp CTA still fits in 34 KiB, so those calls double the number of scheduling lanes. Each window grows in full 32-assignment rounds. There are at most 32 copies of the histogram work at any call length. The extra reads are a deliberate cost. An upper integer guard protects the products and rounding near the signed limit. Calls above 512 experts keep the existing larger-memory launch.

The replay extracts launch_plan and the relevant production kernels and includes the changed moe_route.cuh. The tests inspect CUDA graph nodes for the function pointer, grid and block size, including fallbacks. Each of five boards runs 288 CPU checks with exact slot maps, token numbers, expert IDs, job offsets and lengths, total count, zeroed tickets and guard words. A total of 222 timed configurations per board use the new path. Widths 7 and 128 and boundaries on either side of the change are deliberate stressors.

## Measurement protocol

The primary geometries are 128/8, 256/8 and 512/10 experts/top-k. The three generated distributions are uniform (skew 0), biased toward one quarter (1) and deterministic balance (2). In distribution 3 every token selects the same ranks, stress testing contention. An additional family uses two or three experts per token on sparse, irregular widths. The in-tree route test checks the exact prefill thresholds with a separate concentrated pattern.

Each measured launch uses a graph of three repeated kernels, reporting the per-launch time. The first pilot used eight repeats. All eight timed samples alternate ABBA and BAAB. Average the two observations within each side of a pair, then take the median ratio. A/R are the original planner and a repeat, B reverses the distributed versus one-warp scan, H tests a 32-warp single CTA when the expert counters fit. The strict ratio is the minimum of the median paired ratio and the fastest median R/B/H time divided by the median P time. Aggregate via geometric mean. L and M force the window variants irrespective of their normal size predicate, as a diagnostic only. The prototype ratio also includes those variants, even where an identical launch repeats.

The tables.txt columns give GPU or subset, cells, arithmetic mean before/after in microseconds, paired ratio, strict ratio, prototype envelope, minimum strict ratio, count at least 1.05× and count below 1. The bottom lists representative T4096 cases and every strict loss. The real-size and concentrated groups have no losses. Three low-fan-in cases lost, one at T683 E63 top-3 on RTX 4070 Ti and two at T1024 top-2 on RTX 5080.

## Prior experiments

The first pilot slots57 (seed 57797) changed the leader update to an atomic and shuffle. It lost to stock, P at 0.937× across 300 configurations. The independent CTA windows in parts57 (seed 57917) reached 1.768× on the same shape set but repeated reads grew with prompt length. The bounded cap57 pilot (seed 58063) examined 8, 16 and 32 windows. Its Q form reached 1.944×. Its M form was faster on long calls, yet fell to 0.846× on short ones. The final replay uses a new seed, both route variants and explicit checks of the actual launch. The kit proposals retain each experiment's prediction and controls.
