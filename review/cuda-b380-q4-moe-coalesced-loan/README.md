# Publish expert-cache loan prefixes in independent layer blocks

| Grid | Cells | Stock µs | New µs | Paired | Strict | ≥3× | ≥1.05× | Slower | Floor |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Screen | 160 | 39.448 | 5.501 | 7.201× | 7.164× | 160 | 160 | 0 | 3.271× |
| Confirmation | 240 | 40.362 | 5.622 | 7.193× | 7.174× | 240 | 240 | 0 | 3.332× |
| Graph control, screen | 160 | 17.231 | 3.700 | 4.659× | 4.653× | 132 | 160 | 0 | 2.160× |
| Graph control, confirmation | 240 | 18.318 | 3.689 | 4.969× | 4.963× | 204 | 240 | 0 | 2.236× |

The weakest confirmation was e_p9m1, k=4,
rows=64 at 12.003 → 3.588 µs.


The benchmark uses 4–32 affected layers of a 40-layer Qwen4 35B-A3B
trunk. The CSV k is the number of layers and rows the number of slots
(24–128, 256 experts per layer). p6 and p9 model fused and separate
planes at 2048 × 512 projection geometry. m0 uses full prefixes, m1
a partial final layer. The dispatched baseline already uses the
slot-oriented implementation at 64 or more slots and the plane-oriented
one below that cutoff. Neither arm copies payload bytes.

The primary interval includes packing descriptors and enqueueing all
layers. Common validation, geometry construction, arena bookkeeping
and the return path are outside both arms. Graph replay isolates
device-side launch savings. A second run of the screen with a faster
host submission path is under screen-repeat (same kit as screen).
Its 160 eager cells improved 17.973 → 2.867 µs, strict 6.267×,
minimum 2.615× with 145/160 at 3×. Its graph control reached 5.108×.
Host timing matters, particularly for very short prefixes.

A CPU pointer oracle checks all slots and guard entries, missing planes
and partial final prefixes. Extra correctness cases cover holes and up
to 40 layers. Each graph must use freshly relabeled device owners after
capture. The product test adds distinct layer tables and ragged counts.
These are synthetic loan descriptors. The normal resident model path
does not borrow offloaded cache bytes, and the number of layers that a
real prompt borrows depends on its memory pressure.

## Reproduction

Run `bash screen/run.sh` or `bash confirm/run.sh` on an isolated
RTX 5090 with CUDA 12.8.93. Each directory is self-contained.
Keep the recorded run.csv unchanged. Recompute the cell table with
`python3 report.py screen/run.csv confirm/run.csv`. The output
lists number of cells, µs for stock and candidate, factor, counts
above 3× and 1.05×, slower count, minimum and maximum. A is the dispatched computation, R its repeat
and B the proposal. Each CSV row records A1, B1, B2, A2 in µs
regardless of ABBA or BAAB order. The timed interval covers 12 host submissions and completion on a
nonblocking stream, divided by 12, using a steady clock. The second grid
substitutes prebuilt graph replay for eager submissions.

### Publish expert-cache loans for several prefill layers in one grid

- **Regime.** A wider prompt using borrowed offloaded expert slots
  calls the single-layer publication path once per affected layer,
  prior to its first prefill step. The owner-per-slot path accelerates
  a single layer. With a 256-expert Qwen4 trunk, that produces one CTA
  per layer out of 170 SMs on RTX 5090, each in a separate launch.
- **Prediction.** Collect up to 16 independent layer prefixes in one
  grid. A compact descriptor holds plane strides, bank and table
  addresses and the pointer to the live owner array. Stay within
  4 KiB of launch arguments and issue one CTA per layer. Expect 3–10×
  over 4–32 affected layers for the lend metadata operation, with
  full and partial final layers and a residual group under four.
  No change to the take-back copies or cache admission.
- **Acceptance.** Compare submission plus completion at the eager
  metadata boundary and report graph replay as a control. Require
  a strict geometric mean above 1.05× on RTX 5090 with new inputs,
  exact pointer, empty-slot, missing-plane and guard checks against
  the CPU and a repeat of current dispatch. Keep calls below four
  layers on their usual launches. This does not predict prompt
  throughput or the frequency of loans in served requests.
- **Measured.** RTX 5090 at SM120a, CUDA 12.8.93, 240 held-out
  cells, 40.362 → 5.622 µs, strict 7.174×, 240/240 reached 1.05×,
  0 slower, floor 3.332×. The exact oracle passed.
  Graph replay is a control. The primary metric includes eager submission.

