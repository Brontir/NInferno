### Gather all ranks of a wide MoE combine in a single pass

- **Regime.** The standalone generic MoE combine when the current
  dispatcher picks the dynamic eight-rank loop. Above eight ranks its
  second batch starts after the first batch of weighted sums. Smaller
  common fan-ins also carry loop bounds. The specialized short strips
  and short eight-way pair kernel remain separate controls.
- **Prediction.** Expose all slot addresses and load independent expert
  packets together. Visit adjacent output columns of each token together.
  Four or two features per lane trade smaller packets for more CTAs,
  and up to sixteen ranks still fit in registers. Predict a 15–35%
  latency reduction for 9–16 ranks before the bandwidth limit, 5–15%
  for the smaller dynamic cases.
- **Acceptance.** Compare against the actual dispatcher including its
  short exchanges, in several epilogues and grid sizes. Require 5% or
  better against the faster of stock and its self-repeat across two
  families and fresh inputs. Check the complete output bytewise, with
  an ordered CPU FMA calculation, nonfinite data and guards.
- **Follow-up.** The wide gather stays important once there are
  enough CTAs to hide the extra batch. Keep it above the dispatcher's
  existing 96-CTA boundary. Test four-value packets on both sides,
  with the current eight-way specialization and 1–4 token high-fan-in
  exchange left untouched. Include every fan-in from 1 through 16.
- **Confirmation.** A separate seed and a denser set of packet tails,
  all six epilogues and device-side dependencies for correctness.
  Time four epilogues on fresh dimensions and preserve the original
  control cases outside the 96-CTA boundary.
