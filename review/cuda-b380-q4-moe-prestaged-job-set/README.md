# Consume prestaged expert tables from existing job IDs

| Grid | Cells | Stock µs | New µs | Paired | Strict | ≥3× | ≥1.05× | Slower | Floor |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Screen | 120 | 7.069 | 5.402 | 1.312× | 1.306× | 0 | 120 | 0 | 1.086× |
| Confirmation | 216 | 4.660 | 3.353 | 1.390× | 1.387× | 0 | 216 | 0 | 1.077× |

The weakest confirmation was use6h52s3w32, k=256,
rows=8192 at 3.316 → 3.074 µs.


A, with repeat R, is the current one-CTA active flag scan. Arm V forces
the #2960 long-prompt two-launch consumer below its regular threshold as a
control. It took 1.285× the proposed time across the confirmation,
minimum 1.160×. The 4096-token slice reached 1.585× over dispatch.
The original 2–5× prediction overstated the gain. This is a smaller
improvement and no cell reached 3×.

Rows are assignments, k is expert count. The format shows plane count,
resident percentage target, distribution s0–5 and job width w32/w64.
Distributions cover random top-eight, the same eight, half the pool,
a last-row arrival, and three or seven common choices. The independent
CPU oracle checks all table addresses including unchanged entries,
missing planes, pointer maps, stats, plan header, guard regions and
inputs. Additional untimed cases disable the cache or counters and
check a 16-wide job list. A focused product regression runs a real
planner ahead of the consumer with a partially filled staging bank.

The timing starts with the existing job list ready. Neither the work
to produce that list nor any cache payload copies are counted. The
small synthetic planes model pointer metadata, so this is not a PCIe
or served-model speed prediction.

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

### Consume a prestaged layer from its job identities alone

- **Regime.** After the first offloaded layer, the next prompt call
  normally inherits a prestaged bank. The untiled path already holds
  job identities. The old consumer reads every assignment a second
  time to mark active experts. A bank with no staging slots left needs
  no priority order, row counts or copy destinations.
- **Prediction.** One shared flag per expert, set by the positive jobs
  in an existing plan on the same stream. A Qwen4 35B-A3B call of
  1024–4096 tokens at top eight and 32 or 64 columns reads under
  16% of its old integer traffic. Expect 2–5× over the current
  single-CTA consumer for 256 experts, and an advantage over forcing
  the two-kernel grid used on longer prompts.
- **Acceptance.** Compare all published pointers, plan header, counters,
  guard slots and unchanged inputs to a CPU oracle. Include sparse and
  late hits, full and partial caches, both table counts and job widths.
  Require strict confirmation improvement of at least 1.05× on RTX 5090
  and report the long-path control. Leave admission, copy planning and
  tiled calls unchanged. This measures only prestage consumption.
- **Measured.** RTX 5090 at SM120a, CUDA 12.8.93, 216 held-out
  cells, 4.660 → 3.353 µs, strict 1.387×, 216/216 reached 1.05×,
  0 slower, floor 1.077×. The exact oracle passed.

