### Normalize Gemma 4 per-expert NVFP4 inputs with a split E4M3 inverse

- **Regime.** The default A4 prompt on SM120a encodes a column per
  assignment with that expert's supplied divisor. It pays sixteen FP32
  divisions by the same decoded E4M3 number. A reciprocal multiplication
  by itself does not preserve midpoint ties.
- **Prediction.** Split 1/s into a downward-rounded high term and a
  nonnegative residual. Form each quotient with one low product and
  one final FMA. The E4M3 denominator guarantees a margin at FP32
  rounding midpoints over the range that can affect E2M1. Compare
  the existing dense A4 residual correction and a full division.
  Check every finite scale and both signs adjacent to every E2M1
  midpoint. Expect at least 15% for this default SM120a input stage.
- **Acceptance.** Compare against master and a stock repeat. Require a strict
  geometric mean above 1.05x on multiple Blackwell GPUs and repeat on unseen
  inputs. Check the numerical contract independently as well as output bytes.
  Include regressions, bounds and controls. Claim only the measured stage.
