# Rank top-eight tiled prompt misses with paired expert lanes

| Grid | Cells | Stock µs | New µs | Paired | Strict | ≥3× | ≥1.05× | Slower | Floor |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Screen | 120 | 38.206 | 4.841 | 7.894× | 7.887× | 120 | 120 | 0 | 3.789× |
| Confirmation | 160 | 44.536 | 5.333 | 8.355× | 8.346× | 160 | 160 | 0 | 3.771× |

The weakest confirmation was p9s3w0h61, k=256,
rows=32776 at 19.938 → 5.286 µs.


The measured unit is the complete copy planner, including both new
launches. Unchanged PCIe transfers and expert products are excluded.
The first offloaded layer or a layer without a prestaged predecessor
can use this. Fully resident layers cannot.

In the tables k is the bank size, rows counts route IDs (divide by
eight for tokens). p6/p9 means six or nine planes, s0/1/2/3/7 selects
uniform, mixed hot, cyclic, concentrated or 127-expert input, h0/h61
is the requested cache coverage in percent. V forces the long plan
outside its normal regime. The CPU stable sort checks live entries,
ordered copy sources and destinations, counters, holes, guard words and
input immutability. Focused product tests check the physical copied
planes, partial capacity, empty entries, padding, counters and both
dispatch boundaries.

Forcing the longer-prompt solution from #2959 below its production threshold
is a stronger alternative to the one-CTA dispatcher. In the confirmation
it took 1.120× the candidate time across 160 cells, with all ratios at
least 1.062×. In the initial screen that ratio was 1.146× with two
losses in 120 cells, minimum 0.940×. The table's large factor refers to
the current dispatcher only. Most of it could also be recovered by
widening the older kernel's applicability.

## Reproduction

Run `bash screen/run.sh` or `bash confirm/run.sh` on an isolated
RTX 5090 with CUDA 12.8.93. Each directory is self-contained.
Keep the recorded run.csv unchanged. Recompute the cell table with
`python3 report.py screen/run.csv confirm/run.csv`. The output
lists number of cells, µs for stock and candidate, factor, counts
above 3× and 1.05×, slower count, minimum and maximum. A is the dispatched computation, R its repeat
and B the proposal. Each CSV row records A1, B1, B2, A2 in µs
regardless of ABBA or BAAB order. The timed interval uses CUDA events around a repeated CUDA graph.
Each ABBA or BAAB pair averages two intervals per arm, divided by
the number of invocations in the graph.

### Pair stable miss ranks with compact expert histograms before a tiled prompt

- **Regime.** An offloaded generic Qwen4 prefill splits at 4096 tokens. Its
  count of eight choices per token stays at or below 131072 through 16384
  tokens. No per-tile job list is available yet. The general planner on an
  independent layer without a prestaged bank sends the entire list to 256
  threads. With 256 experts, each thread issues up to 512 dependent shared
  updates before the serial priority comparisons.
- **Prediction.** Split 32769–131072 choices over 32 producers. Cut the
  partial counts from 32 to 16 bits and the expert stride from 512 to 256.
  Use two lanes per expert and population count over pairwise ordered
  comparisons to publish stable slots. Expect 3× over current dispatch and
  test the previously proposed long-prompt route forced at shorter lengths.
- **Acceptance.** On RTX 5090 at 256 experts and eight distinct picks per
  token, require stable order, unchanged plane pointers, inactive entries,
  counters and guards against an independent CPU solution, and a strict
  geometric mean above 1.05× on unseen inputs. Measure the complete copy
  planner including every new launch, excluding unchanged transfers;
  compare uniform, hot, ties and concentrated sets with and without cache.
  Publish slower cells and both the forced alternative and repeat controls.
- **Measured.** RTX 5090 at SM120a, CUDA 12.8.93, 160 held-out
  cells, 44.536 → 5.333 µs, strict 8.346×, 160/160 reached 1.05×,
  0 slower, floor 3.771×. The exact oracle passed.
  The forced long-prompt route in this band is only 1.120× slower.

