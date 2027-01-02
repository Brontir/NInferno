### Widen E2M1 group input gathers at full vector occupancy microbrev

- **Regime.** Native NVFP4 and MXFP4 E2M1 input embeddings with at least 1024 complete
  128-thread blocks of eight output values. Smaller grids and views without packet alignment
  stay on the ordinary launcher.
- **Counted law.** The first implementation reduced time on NVFP4 but many MXFP4 shapes near the
  previous cut-over lost time. Use 128 lanes and evaluate exact paired code widening plus
  separate exponent multiplication. Compare full packets, a more conservative threshold and the
  existing lane count.
- **Prediction.** Expect 8 to 25% less time per full prefill gather. Check both formats and
  retained small cases across architectures.
- **Check.** Compare every BF16 output against an independent CPU decoder including signed
  zeros. Check scattered ids, repeated ids, offset outputs, threshold edges and guards. Include
  NVFP4 scale permutations and separate stacked divisors where applicable. Require exact results
  and a conservative gain of 5% across the primary grid on at least two GPUs. Reject repeatable
  control regressions above 2% in the aggregate. Report slower cells and controls separately.
