### Pair stable miss ranks with compact expert histograms before a tiled prompt

- **Regime.** An offloaded generic Qwen4 prefill splits at 4096 tokens. Its
  count of eight choices per token stays at or below 131072 through 16384
  tokens. No per-tile job list is available yet. The general planner on an
  independent layer without a prestaged bank sends the entire list to 256
  threads. With 256 experts, each thread issues up to 512 dependent shared
  updates before the serial priority comparisons.
- **Prediction.** Split 32769–131072 choices over 32 producers. Cut the
  partial counts from 32 to 16 bits and the expert stride from 512 to 256.
  Use two lanes per expert and population count over pairwise ordered
  comparisons to publish stable slots. Expect 3× over current dispatch and
  test the previously proposed long-prompt route forced at shorter lengths.
- **Acceptance.** On RTX 5090 at 256 experts and eight distinct picks per
  token, require stable order, unchanged plane pointers, inactive entries,
  counters and guards against an independent CPU solution, and a strict
  geometric mean above 1.05× on unseen inputs. Measure the complete copy
  planner including every new launch, excluding unchanged transfers;
  compare uniform, hot, ties and concentrated sets with and without cache.
  Publish slower cells and both the forced alternative and repeat controls.
