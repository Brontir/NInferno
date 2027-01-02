### Consume a prestaged layer from its job identities alone

- **Regime.** After the first offloaded layer, the next prompt call
  normally inherits a prestaged bank. The untiled path already holds
  job identities. The old consumer reads every assignment a second
  time to mark active experts. A bank with no staging slots left needs
  no priority order, row counts or copy destinations.
- **Prediction.** One shared flag per expert, set by the positive jobs
  in an existing plan on the same stream. A Qwen4 35B-A3B call of
  1024–4096 tokens at top eight and 32 or 64 columns reads under
  16% of its old integer traffic. Expect 2–5× over the current
  single-CTA consumer for 256 experts, and an advantage over forcing
  the two-kernel grid used on longer prompts.
- **Acceptance.** Compare all published pointers, plan header, counters,
  guard slots and unchanged inputs to a CPU oracle. Include sparse and
  late hits, full and partial caches, both table counts and job widths.
  Require strict confirmation improvement of at least 1.05× on RTX 5090
  and report the long-path control. Leave admission, copy planning and
  tiled calls unchanged. This measures only prestage consumption.
