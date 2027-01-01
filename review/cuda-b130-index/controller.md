## Parallelize the Inkling 2 controller updates before the ordered RMS fold

The existing controller_norm_kernel applies four tanh calls per BF16 pair. A row of 2,304 values has 1,152 pairs. The ordinary CTA needs up to five live pairs per thread before the RMS collective. Use three groups of 256 threads to issue at most two pairs per lane. Keep each updated BF16 pair in registers. Stage only its FP32 sum of squares.

The first 256 logical lanes read those pair sums in the original order, then reproduce the same eight warp sums. Each warp repeats the final eight-lane tree and broadcasts lane zero's scale. The rounded update, FP32 accumulation order, epsilon and final weight multiplication stay intact.

The new route applies after the existing input and alias validation. It requires a three-controller group, width 2304, one to eight columns and no more blocks than SMs. Other calls retain the original dispatch. This path follows the Q/K/V gain and forget expansions. #2625 changes normalization of the pair inputs upstream of Down. The two patches apply in either order.

## Results

Pinned Inkling 2 Mini UD-IQ3_XXS block 15 attention norm, epsilon 1e-6 and generated BF16 current, message, gain and forget planes. T1–8 with a common current or separate four-byte-offset planes. Times are medians in µs per group over 16 cases per GPU. Ratios are geometric means of paired speedups.

| GPU | Shipping → proposed | Speedup | Minimum |
|---|---:|---:|---:|
| RTX 3060 | 3.708 → 2.719 | 1.306× | 1.191× |
| RTX 3090 | 3.770 → 2.685 | 1.335× | 1.227× |
| RTX 5070 Ti | 4.526 → 3.415 | 1.328× | 1.304× |
| RTX 5080 | 2.248 → 1.663 | 1.349× | 1.323× |

All 64 changed cells cleared 1.05×. The combined ratio was 1.329×, or 1.344× at T3–4. Against the fastest of shipping, a five-pass loop and a fixed width on the existing CTA, the combined ratio was 1.297× with a 1.176× minimum. T9 retains the previous launch and measured 1.000× in the aggregate. The RTX 5070 Ti and 5080 reported 1350 and 172 MHz before compilation. Compare within each board.

The main gain comes from increasing the number of threads doing independent updates. With the new layout, publishing one scale through a further block barrier reached 1.310×. Repeating the final fold locally reached 1.329×. The two-team layout reached 1.230×. The four-team pilot lost on wide grids. The SM89 graph fixture showed 24 grouped calls per step at T1–8 for fast and exact profiles. These are isolated kernel timings.

## Checks

- Every active output byte and guard matched the shipping kernel across 24 visits. The holdout includes saturated gain and forget values. The test captures the actual kernel and CTA in every candidate graph and checks 72 boundary launches. The latter use a scoped copy of the validated launch tail. The repository test also compares against the separate controller and RMS calls and checks alias refusal.
- No new global workspace or launches. The kernel owns 4,640 bytes of shared arrays. The SM120a ELF reports 5,664 bytes. The two SM86/89 device links and their #2625 combinations passed. The SM120a controller PTX has no griddepcontrol instructions. All 81 existing entry points retained identical instruction words on SM86, SM89 and SM120a with Windows CUDA 13.4.59. The new kernel adds 6,016, 6,016 and 7,424 padded bytes respectively. Its instruction words match the test, including when built together with #2625.
- The evidence includes paired timings, the rejected alternatives, the reproducible public range fetch, and checks for ELF resources, PDL and the combined source.
