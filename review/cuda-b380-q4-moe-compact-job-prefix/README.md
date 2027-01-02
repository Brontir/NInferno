# Pack two-word job coordinates for resident top-eight MoE prompts

| Grid | Cells | Stock µs | New µs | Paired | Strict | ≥3× | ≥1.05× | Slower | Floor |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Screen | 112 | 19.112 | 9.630 | 1.987× | 1.983× | 14 | 112 | 0 | 1.083× |
| Confirmation | 192 | 18.516 | 8.983 | 2.064× | 2.059× | 28 | 192 | 0 | 1.105× |

The weakest confirmation was E256_w64_d0, k=8,
rows=4097 at 9.200 → 8.324 µs.


The interval includes all three plan launches. No projection, route
scoring, expert math or copy is counted. The dispatch applies to the
generic resident route. The fused SparseMoe route and small offloaded
tiles do not use this full prompt plan. Only 28 of 192 confirmation
cells reach 3×. This is a smaller improvement.

Rows are prompt tokens, k is fan-in, w is job width (8/16/32/64)
and d0/1/2/3 is uniform, concentrated, 32-expert or mixed hot routing.
A CPU stable grouping reconstructs both slot maps, every job field,
unused jobs, ticket clearing and guard words. Extra checks include
repeated IDs, a maximal run and both sides of the scatter switch.
The product regression covers new endpoints and both scatter shapes.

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

### Pack short per-tile prefixes for the resident top-eight planner

- **Regime.** At 4097–16383 tokens with 256 experts and top-eight routing,
  the resident planner replicates the whole route scan up to 32 times,
  then leaves one thread to emit all jobs for a concentrated expert.
  The long planner requires 2048 writable entries per tile. A 64-way
  split here only guarantees 512.
- **Prediction.** Give 64 tiles 512–2048 choices each. Pack both per-expert
  metadata words into the unfilled local inverse map, exploiting the
  bounded tile counts and 8/16/32/64 job widths. Rank each choice locally
  once, use the job boundary lane to publish, then overwrite the metadata
  only after a block-wide handoff. Expect 2–4× over the dispatched plan.
- **Acceptance.** Require the complete plan on RTX 5090, including
  ticket resets and unused slots, to match an independent CPU solution.
  Include held-out token counts at each end, full, concentrated and hot
  route distributions and each job width. Report the strict paired
  geometric mean over the whole selected grid against the dispatched plan
  and a repeat of that plan. Accept above 1.05× and record slower cells.
- **Measured.** RTX 5090 at SM120a, CUDA 12.8.93, 192 held-out
  cells, 18.516 → 8.983 µs, strict 2.059×, 192/192 reached 1.05×,
  0 slower, floor 1.105×. The exact oracle passed.
  The 2–4× prediction holds in aggregate, with only 28/192 reaching 3×.

