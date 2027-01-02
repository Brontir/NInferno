### Stage ragged Qwen4 MTP inputs and the backend rows as one device operation

- **Regime.** Qwen4-35B-A3B joint prompt with MTP, two through eight clients on RTX 5090.
  No gap-map timing. The joint MTP loop of TextContext::prefill_rows_impl handles each
  sequence separately, with an independent backend row even for a partial prompt.
- **Law.** The token column except each row's last is already resident one position ahead.
  A partial last column comes from the next host token, a final one from the compact draw.
  Instead of up to three copies per client, publish all boundaries and backend rows in
  kernel arguments, and reuse the dead, private BF16 head scratch as I32 storage.
  Preserve the sequential calls of the MTP block and their own KV, positions and tails.
- **Prediction.** At least 3x over the complete input transfer group, timed eagerly on
  mixtures of finishing, continuing and single-token rows. Require bitwise agreement on
  every token and backend row, aggregate gain >=5% and no regression in confirmation.
  Include independent host allocations and an already-pinned control.
