### Retain a row of NVFP4 residual quantization across the peak

- **Regime.** On sm_120a the grouped two-term FP4 preparation reads a BF16 row twice.
  Of the 256 threads per row only 32 have work at K=512, 72 at 1,152, 128 at 2,048.
  Each of the two first scales requires a separate residual and two second terms.
- **Prediction.** One row of at most 4,096 fits in as many warps as have groups, with one
  load per group and one warp peak instruction rather than five shuffle pairs. Retaining
  the values across the row peak should cut at least 15% for K of 512 and 1,152 and 5%
  beyond. Compare with trying the two first scales in parallel instead. Keep every FMA of
  the error fold and the earlier winner on ties.
- **Acceptance.** A geometric mean of at least 1.05x against the faster of two stock repeats
  on two or more sm_120a GPUs. Include all tested widths and lengths in reporting. Require
  byte identity of both residuals, scales and factors, guard regions and a sampled finite
  host oracle independent of the GPU encoders. Claim only the measured preparation.

### Give an MXFP8 activation one warp of contiguous 32-value blocks

- **Regime.** On gpt-oss-20B the 2,880 BF16 values of each row take 90 blocks and two pad
  blocks. At fewer than 192 slots per expert, a single thread often quantizes all 32 values.
  Above that, the 128-slot kernel reads 16 values per thread in two transactions at stride
  32 bytes, then stores two halves with gaps. Both compute 64-bit row division per thread.
- **Prediction.** Have an octet read neighbouring quartets and scatter one E4M3 word per
  lane in the order the selected MMA consumes. A row is tiled explicitly to avoid wide
  division, including the two zero blocks. Test four and eight lanes. Expect >=15% at
  128–1,408 tokens, >=10% beyond 1,536.
- **Acceptance.** Require at least 1.05x geometric mean against the best existing pack for
  each retained layout on two GPUs, including an independently forced warp pack where
  available. Check row padding, signed zeros, nonfinite cases, finite scalar E4M3 oracle
  and guards. Report losses. Only the activation pack is timed.

- **Confirmation plan.** The screening comparison of retained rows against parallel residual
  search selected retained rows for the A4x2 pack at K up to 4,096 (V). Larger rows keep a
  two-pass scan. For narrow MX8 on gpt-oss select the quad Q, and keep the wide path intact
  because it lost the screen. Require the margin above on all held-out K and row timings,
  aggregated per GPU. Add previously unseen lengths and separate data. Keep every failure.
