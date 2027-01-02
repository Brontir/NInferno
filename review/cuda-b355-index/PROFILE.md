# Choosing representative profiling workloads

[Review index](README.md) · [Per-GPU data](by-device.csv) · [Coverage](GPU.md)

22 of 25 primary changes reached at least 3× on **each tested GPU type** when aggregated within a device type. 108 of 113 device-level ratios reached 3×. The five other device-level ratios are listed below. This is stricter than the overall primary threshold and less strict than a minimum across every input.

The range is the smallest and largest difference between the two time columns for a GPU, in microseconds per measured operation. The first row has the greatest lower end of that range. The floor is the lowest GPU-level ratio. Neither statistic is a confidence bound. A launch group, host submission, entire table and a single kernel can represent very different amounts of work. Use these numbers to choose what to profile. Do not sum them.

| Draft | Measured operation | GPU types | Time saved per operation, µs | GPU ratio floor |
|---|---|---:|---:|---:|
| [#2959](https://github.com/Brontir/NInferno/pull/2959) | parallelize route counting before tiled MoE staging | 3 | 144.82–169.05 | 21.884× |
| [#2952](https://github.com/Brontir/NInferno/pull/2952) | copy the planes of a single paged KV fork together | 4 | 112.16–239.26 | 24.239× |
| [#2988](https://github.com/Brontir/NInferno/pull/2988) | scan aligned bias vectors in the BF16 head bound | 4 | 91.09–169.14 | 3.364× |
| [#2973](https://github.com/Brontir/NInferno/pull/2973) | form ordered file-backed MoE requests from compact counters | 5 | 87.53–115.80 | 10.460× |
| [#2949](https://github.com/Brontir/NInferno/pull/2949) | batch draws and logprobs across adjacent joint prompt slots | 5 | 58.52–90.46 | 3.217× |
| [#2974](https://github.com/Brontir/NInferno/pull/2974) | build long MoE route maps from 64 disjoint slices | 5 | 57.68–83.53 | 2.614× |
| [#2990](https://github.com/Brontir/NInferno/pull/2990) | advance Qwen4 joint PLE histories in three independent dilation chains | 4 | 50.49–63.01 | 2.068× |
| [#2957](https://github.com/Brontir/NInferno/pull/2957) | batch fragmented sliding-ring transfers and resets across all planes | 5 | 48.94–75.49 | 3.488× |
| [#2963](https://github.com/Brontir/NInferno/pull/2963) | publish sparse request logit offsets in the destination lane | 5 | 28.14–98.53 | 5.539× |
| [#2964](https://github.com/Brontir/NInferno/pull/2964) | initialize the repetition and resumed-answer histogram from short token blocks | 5 | 27.33–97.33 | 4.606× |
| [#2987](https://github.com/Brontir/NInferno/pull/2987) | compact Gemma 4 inputs in place at the final KV owner | 5 | 21.90–51.56 | 13.509× |
| [#2953](https://github.com/Brontir/NInferno/pull/2953) | move a short DFlash cyclic KV frontier in one grid | 4 | 18.14–39.99 | 9.757× |
| [#2956](https://github.com/Brontir/NInferno/pull/2956) | reuse expert job counts for untiled MoE staging | 4 | 18.10–22.79 | 3.891× |
| [#2989](https://github.com/Brontir/NInferno/pull/2989) | publish Qwen4 trunk tails into all prompt images in one grid | 6 | 13.78–17.24 | 9.107× |
| [#2960](https://github.com/Brontir/NInferno/pull/2960) | mark long prestaged prompt routes across 32 blocks | 4 | 13.62–26.40 | 3.450× |
| [#2985](https://github.com/Brontir/NInferno/pull/2985) | retain joint prefill frontiers alongside the per-request finite check | 5 | 12.38–27.64 | 6.595× |
| [#2962](https://github.com/Brontir/NInferno/pull/2962) | skip empty speculative ranks and replay only live greedy acceptance blocks | 4 | 11.03–60.34 | 3.203× |
| [#2983](https://github.com/Brontir/NInferno/pull/2983) | filter ragged Inkling prefill keys and values in one register grid | 5 | 10.65–14.67 | 3.062× |
| [#2971](https://github.com/Brontir/NInferno/pull/2971) | build Qwen4 PLE inputs from resident prompt IDs | 7 | 7.29–14.14 | 3.826× |
| [#2982](https://github.com/Brontir/NInferno/pull/2982) | gather both MTP tail vectors and all three M-RoPE axes together | 5 | 6.78–14.97 | 4.564× |
| [#2958](https://github.com/Brontir/NInferno/pull/2958) | move selected joint prompt columns in one launch | 3 | 6.15–10.85 | 4.561× |
| [#2984](https://github.com/Brontir/NInferno/pull/2984) | prepare Qwen4 pools across ragged dense clients in one grid | 4 | 6.05–12.98 | 4.089× |
| [#2980](https://github.com/Brontir/NInferno/pull/2980) | expand Gemma 4 sliding-window page tables from a single period | 4 | 5.05–20.74 | 3.749× |
| [#2961](https://github.com/Brontir/NInferno/pull/2961) | scatter forced-token counts in a single grid across active lanes | 4 | 3.02–3.82 | 4.366× |
| [#2986](https://github.com/Brontir/NInferno/pull/2986) | reuse projected GDN convolution for short NVFP4 snapshots | 4 | 2.11–13.43 | 2.226× |

## Device-level ratios below 3×

| Draft | GPU | Ratio | Minimum case |
|---|---|---:|---:|
| [#2986](https://github.com/Brontir/NInferno/pull/2986) | RTX 5090 | 2.226× | 1.567× |
| [#2974](https://github.com/Brontir/NInferno/pull/2974) | RTX 3060 | 2.614× | 1.379× |
| [#2974](https://github.com/Brontir/NInferno/pull/2974) | RTX 4060 Ti | 2.921× | 1.319× |
| [#2990](https://github.com/Brontir/NInferno/pull/2990) | RTX 3060 | 2.068× | 1.636× |
| [#2990](https://github.com/Brontir/NInferno/pull/2990) | RTX 4060 Ti | 2.861× | 1.313× |

## What to count on a served model

Start with the unmodified model, record matching calls and the fraction of total wall time on the critical path. For example, speeding up a 1% serial component by 10× can only take 0.9% off elapsed time if everything else stays fixed. Time concurrent GPU work with a trace to avoid adding overlapping intervals. If the branch never runs, mark the workload as uncovered. Keep an ordinary run with the branch disabled as a control.

- For [#2959](https://github.com/Brontir/NInferno/pull/2959) count whole-prompt counting calls before expert staging. Include the expert reads in the second measurement for [#2973](https://github.com/Brontir/NInferno/pull/2973). Their cost can dominate.
- For [#2952](https://github.com/Brontir/NInferno/pull/2952) force forks from partially filled pages. Record the fork rate and tail length. Independently count the cyclic or fragmented pages for [#2953](https://github.com/Brontir/NInferno/pull/2953) and [#2957](https://github.com/Brontir/NInferno/pull/2957).
- For [#2988](https://github.com/Brontir/NInferno/pull/2988) compare requests that populate logit bias with ordinary requests without that table. Inspect bias sign, alignment and whether the BF16 pruned-head path actually runs.
- For [#2949](https://github.com/Brontir/NInferno/pull/2949) vary the number of adjacent completed slots, logprobs and which rows need sampling. For [#2987](https://github.com/Brontir/NInferno/pull/2987) verify that the compaction overlaps its source.
- For [#2986](https://github.com/Brontir/NInferno/pull/2986) record projection time separately from the convolution, then include both. For [#2990](https://github.com/Brontir/NInferno/pull/2990) retain the direct comparison with the long-prompt alternative as well as today's dispatch.

Confirm matching tokens or distributions for the selected sampling regime and count graph rebuilds. Alternate the order of baseline and update after warmup. Report prompt and decode latency separately by concurrency, including a mixed session that transitions between sampling modes.
