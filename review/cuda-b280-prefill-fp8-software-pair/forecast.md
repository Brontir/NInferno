### Widen pairs of E4M3 codes without a native FP8 conversion softh

- **Regime.** Generic row-F32 and B128-F32 E4M3 input tables. Devices without native FP8 pair
  widening, prefill starting at the established 512 four-value CTAs. Short prompts and native
  FP8 devices as controls.
- **Counted law.** Scalar software casts include special-case normalization on pre-Ada devices.
  Decode two adjacent bytes directly via the existing pair widening, restore both reserved NaNs,
  and keep the original float scale multiplication. Avoid extra packets and preserve the
  original gather geometry.
- **Prediction.** Expect more than 20 percent faster prefill on devices without the native
  conversion. Native devices compile the existing branch.
- **Check.** Vary width, token count, row locality and destination alignment. Include every E4M3
  bit pattern. Compare every BF16 word to both the production result and scalar CPU decode.
  Include at least two older GPUs and native-conversion controls. Require exact results and a
  conservative gain of 5% across the primary grid on at least two GPUs. Reject repeatable
  control regressions above 2% in the aggregate. Report slower cells and controls separately.
