# Skip the empty staged tile in the BF16 shared expert score

| Grid | Cells | Stock µs | New µs | Paired | Strict | ≥3× | ≥1.05× | Slower | Floor |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Screen | 30 | 18.167 | 4.259 | 4.266× | 4.261× | 28 | 30 | 0 | 2.324× |
| Confirmation | 60 | 18.379 | 4.168 | 4.413× | 4.406× | 54 | 60 | 0 | 2.283× |

The weakest confirmation was strided, k=2048,
rows=8192 at 19.129 → 8.374 µs.


The screen row is the first dynamic-K prototype (arm B). The
fully-unrolled 2048 implementation (F) was faster in 29/30 cells with
a time ratio of 0.944×. For confirmation, B is the fully-unrolled
implementation in this patch and F the dynamic prototype. The extra
benefit of unrolling alone was 1.056× with 3/60 losses down to 0.983×.
All performance figures are per projection, with generated data.

Against the candidate on the confirmation grid, V and W are unsplit
registered BF16 schedules rmma.m1.n1.w4x1 and rmma.m1.n2.w4x1.
They took 3.715× and 3.806× its time. Z is the unregistered control
rmma.m1.n1.w1x1 (4.611×). Taking the fastest of these three times and
the conservative staged baseline in each cell still leaves 3.714×
geometric improvement, 51/60 at 3× and a 1.992× floor. The packed
inputs alone reached 4.417× vs the staged baseline. Padded activations
also use a nonzero weight offset and strided output. A second run of
the identical confirmation kit under confirm-repeat reached
18.007 → 4.106 µs, strict 4.383×, 54/60 above 3×, floor 2.269×.

Every timed width was compared byte for byte to the staged CUDA output.
Separate exact dyadic cases include very short prefill tails down to
one token. A CPU dot product checks the output including its BF16
rounding, with untouched guard words and gaps required throughout.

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

### Compute the shared expert's one-row staged projection without the empty rows

- **Regime.** The Qwen4 35B-A3B shared score in generic MoE is a
  single BF16 row of 2048 weights. The GB202 prefill table gives that
  shape a 64 by 64 staged tile. The register-MMA single-row override
  does not take this family. The single weight row has no useful
  reuse across the tile's warps along M, and 63 staged rows are zeros.
- **Prediction.** Give eight token columns to an independent warp.
  Walk K in the same order, feed aligned runs directly to MMA, and
  write only the first quad's outputs. Expect a 2–5× geometric speedup
  over the two staged schedules at prefill widths up to 8192 on
  RTX 5090. The regular unsplit register MMA can remove staging too,
  so include the narrow registered schedules as controls.
- **Acceptance.** Keep generic tuning and every other caller unchanged.
  Require exact outputs and guards for arbitrary finite inputs and
  dyadic CPU checks, token tails and strides. Require strict geometric
  means above 1.05× vs the applicable staged schedule and the narrower
  control on independent confirmation data. Keep the staged fallback.
  Performance here is for the shared-score projection only.
- **Measured.** RTX 5090 at SM120a, CUDA 12.8.93, 60 held-out
  cells, 18.379 → 4.168 µs, strict 4.406×, 60/60 reached 1.05×,
  0 slower, floor 2.283×. The exact oracle passed.

