## Short IQ2_S fragment Down in wide grouped prompts

A follow-up to 7164def4a in #2428. Keep a single 128-value visit live for a 32-slot tile and split the 64-slot job into two independent CTAs. Reuse the current IQ2_S selector and its 2048-word shared grid. Each result sees the same sequence of BF16 MMA operations and one final bias and BF16 store. No new workspace, cross-CTA reduction or card/model lookup.

The change applies only to the direct IQ2_S fragment-order register MMA Down stage, native BF16, one subtile, whole 64-row CTAs, K=256/512/768 and schedules 4 or 5. Unsupported layouts, large grids, other codecs and other schedules retain their prior paths. These fragment banks use register MMA even with fast activations because grouped W4A8 does not admit them.

The visible path depends on the actual prefill chunk size. With 256 experts and top eight, the usual 32-slot job covers T=385 through 1024. The 64-slot job begins at T=1025 where the plan admits it. At T=1024, RTX 4090, the UD-IQ2_XS bank took 384.9 -> 286.2 us. At 24 such layers with identical routing costs that would save approximately 2.37 ms per 1024-token chunk. This is a layer-count extrapolation only.

### Measurements

Qwen4 35B-A3B UD-IQ2_XS has 24 of 40 trunk Down banks in IQ2_S. UD-IQ2_XXS has eight. Pinned layers 12 and 28 supplied all 256 experts per bank. Activations and top-eight routes are generated. Values below are absolute medians for the spread route. Ratios summarize 31 cells per GPU across both real banks, including uniform, balanced and a long call.

| GPU | XS layer 12 T=512 us before -> after | XS layer 12 T=2048 us before -> after | XXS layer 28 T=2048 us before -> after | GM vs best / worst paired |
|---|---:|---:|---:|---:|
| RTX 3090 | 614.4 -> 435.7 | 1349.1 -> 970.2 | 1364.5 -> 985.6 | 1.231 / 1.083 |
| RTX 4080 SUPER | 448.0 -> 314.9 | 932.8 -> 672.8 | 929.8 -> 670.7 | 1.241 / 1.098 |
| RTX 4090 | 293.7 -> 209.1 | 619.9 -> 472.5 | 602.1 -> 458.2 | 1.187 / 1.063 |
| RTX 5070 Ti | 1112.0 -> 741.7 | 2435.9 -> 1644.9 | 2434.7 -> 1640.8 | 1.353 / 1.268 |

- Geometric mean 1.356x vs the deployed schedule and 1.252x vs the strongest measured control across 124 real-weight cells. Another 32 synthetic shape cells at K=256/768 yielded 1.323x vs best. Timings are for the isolated Down kernel.
- The comparison uses the median of seven paired ratios per arm from alternating ABBA and BAAB quartets. The controls include the other 32/64-slot tile, the 8-slot subtile and the existing two-visit loop with the staged selector alone. At T=36864 we compare the deployed tile, its 32-slot alternative and the 32-slot selector variant.
- All 156 initial cells cleared 1.05x paired. One noisy case missed that threshold on absolute medians. On RTX 4090, T=36864 the aggregate A and B medians were 7689.2 -> 8122.2 us with five of seven quartets faster and a paired median of 1.091x. The archive retains that whole run.
- Repeating the entire 39-cell suite on a second RTX 4090 host with the same seed gave 8993.3 -> 8073.7 us for the long call, 7/7 wins, 1.112x paired and 1.089x worst quartet. The repeat passed all 353 full-output comparisons. All 39 cells exceeded 1.067x vs the strongest measured control, GM 1.192x across the 31 real cells. It is listed separately in the archive and excluded from the four-board aggregate.
- 1412 whole-output BF16 comparisons in the initial four confirmations, zero mismatches. Bias, partial boundaries, dispatch refusals, guard bytes, a delayed producer on SM120 and raw GGUF CPU spot checks are included. Both Ampere boards favored the more aggressive 4-block screen but incurred spills, and its minimum was weaker on RTX 5090. The 3-block target is shared by all GPUs.
- Compiled the IQ2_S production translation unit on SM89 and SM120a. The common loop leaves all 82 sets of instruction words in the SM89 IQ3_XXS fragment object identical to #2428. The SM89 IQ2_S translation unit also built alongside #2426 with the same instruction words for both prompt Down functions. Added full MoE regression tests passed host syntax checks only.
