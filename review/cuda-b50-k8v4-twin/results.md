## K8V4 short prompts with spare SMs

On a 17-token turn after 2,048 keys at 24/4, the parallel stage
launches only 24 CTAs. A 5090 has 170 SMs. Give each CTA two
query warps for 32 rows and six extra warps to fetch K and
decode V. This takes 48 CTAs. The helpers join every tile barrier,
skip QK and PV, and retire before the row write. Exchange task
bits 1 and 3 for both the V load and its store. Eight workers
then span two pairs in each of four keys, visiting all eight
aligned bank groups per store. The assignment is bijective.

The guard uses the existing parallel tail **after** scheduling.
It requires ceil(group × remaining tokens / 32) × KV heads ×
blocks per launch ≤ SM count. Otherwise the existing paired 64-row
tile runs. The condition applies to K8V4's HeldValues path only.
Sweeps, key cuts, scratch, merge, inverse transform and arithmetic
are unchanged. This targets single-request prefill on sm_80 and newer.
At the measured widths (4 to 64) K8V4 requires the prefill
profile. The invariant and grouped decode paths are unaffected.
The grid uses the scheduled key-block count from visible capacity.
Overallocated capacity may admit fewer calls than these fixtures,
whose timed capacity equals the previous keys plus the new tokens.

### Production launcher and merge, CUDA 12.8 with -rdc=false

A is #2437 at 6a3f5211a. B changes only the V bank permutation in
the original tile. C is this patch. Times in µs are geometric means
of cell medians. Ratios use the median of nine paired trials,
each averaging a shuffled order and the reverse. The stronger
baseline takes the faster of A and B within each trial.

| RTX | Q/KV heads | Admitted | A → C | vs A | vs faster | Minimum vs A |
|---|---|---:|---:|---:|---:|---:|
| 3090 | 16/2, 24/4 | 66 | 122.326 → 112.239 | 1.0898× | 1.0845× | 1.0158× |
| 4070 Ti | 8/2, 16/4 | 71 | 38.583 → 34.936 | 1.1046× | 1.0675× | 1.0308× |
| 4090 | 16/2, 24/4 | 75 | 39.678 → 35.623 | 1.1143× | 1.0772× | 1.0161× |
| 5070 Ti | 8/2, 16/4 | 71 | 68.317 → 62.517 | 1.0927× | 1.0719× | 0.9831× |
| 5080 | 16/2, 24/4 | 66 | 30.699 → 28.656 | 1.0714× | 1.0708× | 1.0000× |
| 5090 | 16/2, 24/4 | 82 | 35.362 → 32.744 | 1.0800× | 1.0798× | 1.0000× |

The 431 admitted cells averaged 48.27 → 44.20 µs, 1.0922× vs A.
383 gained at least 5%, 1 below parity. Against the faster control,
1.0753×, 360 gained at least 5%, minimum 0.9821×.
Of these cells, 79 would have been missed with a 16-row grid.
On that subset 79 gained at least 5% vs A, averaging 1.1163×.

The 169 fallback cells averaged 0.99988× vs A, minimum 0.9956×.
B alone gained 1.0089× vs A there with 72 losses. The patch
keeps the existing kernel on that path.

With prior keys (311 admitted cases), 1.1050× over A. From empty
(120 admitted), 1.0599×. The stronger alternative beat C on
2 cases. The lowest ratio is 0.9821× on RTX 5080 at 24/4,
23 tokens after 0 keys (1.0000× vs A).
On RTX 5070 Ti at 16/4, 4 tokens after 0 keys, A took 29.696 µs,
C took 30.208 µs (0.9831× vs A).
Across the entire fixed test grid including misses, the gain was
1.0654×. The table above refers to admitted cells.

At 24/4, 17 tokens after 2,048, RTX 3090 172.42 → 153.73 µs, RTX 4090 59.90 → 52.99 µs, RTX 5080 47.62 → 44.03 µs, RTX 5090 48.64 → 44.54 µs.
The 3090 has 82 SMs and a 16-row worker grid would need 84.

### Why one 32-row variant

The exploratory kits used -rdc=true. On 150 forced 24/4 points
on 4090, 5070 Ti and 5090 this variant beat ordinary 32 rows in
102/102 eligible cases (1.1408×). It averaged 1.0252× against the
experimental four-warp version (four losses, minimum 0.9630×).
Forcing it outside the one-wave guard cost 35% of throughput,
0.6512× vs A.

One query warp plus seven helpers was slightly faster where both
would fit (32/8 vs 16/8 was 0.9888× across 79 cells). But 32/8
covered 23 more cells, gaining 10.9% over A on them. Counting
each test point once with the original launcher on misses, 32/8
saved 358 µs against 264 µs for 16/8. This compares the two
policies on a fixed grid. Frequencies in traffic could differ.
The patch keeps just 32/8.

### Checks and limits

- Letting this decision change scheduling moved 23 out of
  1,843,200 host schedules. Choosing after scheduling avoids it.
- 1,368 byte comparisons on 684 shapes, including scratch and guards,
  passed. The suite includes padded tails at 6,789 previous keys
  and widths 655/656 after 4,096. Paged keys and values are
  synthetic. Timings cover just prompt attention and merge.
- With #2444's Ampere conversion in all arms, RTX 3060, RTX 3080, RTX 3090
  gained 1.1420× over that baseline on 167 admitted shapes,
  minimum 1.0323× against the stronger control. All 684
  extra byte comparisons passed. The 133 fallbacks gave 0.99921×.
- The original standalone build used -rdc=true. On six cards
  it averaged 1.0984× over A (431 admitted cells), 1.0785×
  against the stronger control, minimum 1.0000×. With #2444
  the two Ampere tests gained 1.1659× on 101 admitted cells.
  The main results use the attention object's -rdc=false mode.
- Local CUDA 13.4.59 disassembly matched all seven existing
  FP8, BF16 and K8V4 CTA instruction streams at 24/4 on each of
  sm_86, sm_89 and sm_120a. One new instantiation per geometry.
- ptxas reports 255 registers per thread, up to 20 B spill
  stores and 20 B loads. At 256 threads the new CTA occupies
  nearly the full register file of one SM. Only the single-wave
  subset is eligible.
- Added an in-tree prefix comparison on either side of the guard.
  Host syntax passed and a standalone CPU check confirmed all
  eight schedule points. The full in-tree GPU suite remains to run.
  The focused case is in
  `ninferno_softmax_attention_test --prefill-shapes-only --kv-dtype k8v4`.
- The replay includes an example conflict resolution with the
  BF16/FP8 short-turn work in #2446. The two orders give the same
  tree. The merged source has no GPU timing here. These timings
  concern this K8V4 change in isolation
  except for the explicit #2444 cross-check.
