### Restore GGML fragment rows with fixed word and byte transposes

- **Regime.** Host expert kernels need published GGML bytes.
  A fragment row currently invokes a byte-level map for each
  four-block group or superblock, immediately before consumption.
- **Prediction.** On x86-64 all four inverse maps are fixed
  128-bit lane permutations. Use only SSE2, allow unaligned
  buffers and retain the untouched natural tail. Target 3×
  shorter inverse conversion for Q4 and IQ rows in CPU MoE.
  Check every format and streaming data, including short tails.
- **Acceptance.** Compare against master and a stock repeat. Require a strict
  geometric mean of at least 1.05x on multiple GPU families and repeat on unseen
  inputs. Check the numerical contract independently as well as output bytes.
  Include regressions, bounds and controls. Claim only the measured stage.
- **Confirmation.** Reassemble rows from the configured CPU
  expert formats. Verify each result against both the host
  bytes and the real AVX2 GGML dot on the original rows.
  Measure through one dot per row as an additional control.
