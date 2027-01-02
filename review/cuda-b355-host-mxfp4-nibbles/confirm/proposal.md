### Unpack host MXFP4 rows with two nibble interleaves

- **Regime.** CPU expert offload accepts native MXFP4.
  Each stored block has sixteen adjacent-nibble pairs and
  an exponent in another plane. The GGML consumer needs
  the exponent and sixteen pairs separated by 16 positions.
- **Prediction.** Split and interleave nibbles in SSE2 on x86-64.
  Preserve the 17-byte stride. Target 3× shorter conversion
  and a positive gain through GGML's MXFP4 by Q8_0 dot.
  Check all bytes and real CPU dot results independently.
- **Acceptance.** Compare against master and a stock repeat. Require a strict
  geometric mean of at least 1.05x on multiple GPU families and repeat on unseen
  inputs. Check the numerical contract independently as well as output bytes.
  Include regressions, bounds and controls. Claim only the measured stage.

- **Confirmation.** Recheck adjacent and long strides with new
  bytes and real AVX2 dots. Include K not divisible by 256.
  Keep all rows and controls in the full matrix.
