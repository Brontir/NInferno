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
