### Coalesce short Qwen4 GDN histories and their split prefill outputs

- **Regime.** Qwen4-35B-A3B joint prefill on RTX 5090. The gap map has no row for
  adjacent convolution parts. At aeca5ceaa, gdn_mix issues one causal_conv1d_silu_split
  per independent history at each of 30 GDN layers. Target 4–8 rows of 1–8 columns,
  BF16 2048 / 2048 / 4096, no captured intermediate states.
- **Law.** N small launch grids reach at most 64 blocks per launch at T=1. Even the
  256-block short grid spends one warp on history and taps before a block barrier. Each
  prompt reads or writes 8192 × (10 + 2T) BF16 values without reuse between launches.
  A 170-SM 5090 has a 1792 GB/s DRAM ceiling. Combine launches and keep the three inputs
  in registers for each lane, preserving the four FP32 products and SiLU.
- **Prediction.** 0.15–0.33 of serial launch time for adjacent four-to-eight-way short
  rows, less gain with long rows or graph replay. Timings include all Q, K, V writes
  and all history stores. Check 2–3 rows outside the route and graph replay separately.
- **Acceptance.** Exact BF16 state and split arrays against stock, in-place or disjoint
  histories, plus a naive FP64 check. Require 1.05x aggregate. Longer, unrelated or
  overlapping parts stay on the serial path.

