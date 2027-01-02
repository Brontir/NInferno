### Keep enough independent blocks on Q8 prefill octets signedlarger

- **Regime.** Native Q8 G32 embeddings with at least 2048 complete 1024-value groups of output.
  Above 2048 features, bypass dedicated width 5120. Include the prior 1024-block regime as a
  control.
- **Counted law.** The earlier 128-lane layout gave 1.107x strict but 62 slower primary cases
  out of 540, mostly near the 1024-block boundary. Compare 128 lanes and 64 lanes to distribute
  work more evenly. Use the same input threshold for all GPUs to maintain at least 4 MiB of
  output in full groups. Compare a native half-scale load only on aligned scales.
- **Prediction.** Expect 8 to 20% lower time on large prompts and fewer slow cases. Track the
  prior 2 to 4 MiB range separately for the trade-off.
- **Check.** Recheck the independent scalar unpack, sign, FP16 scale, repeated id, destination
  guards, 1024- and 2048-block boundaries and nearby token counts. Require exact results and a
  conservative gain of 5% across the primary grid on at least two GPUs. Reject repeatable
  control regressions above 2% in the aggregate. Report slower cells and controls separately.
