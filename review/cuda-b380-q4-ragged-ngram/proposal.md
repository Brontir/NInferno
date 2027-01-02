### Build independent Qwen4 n-gram windows at joint prompt boundaries

- **Regime.** Qwen4-35B-A3B joint prefill, 2–8 clients, 3-grams on RTX 5090. The earlier
  unsplit PLE proposal never handles this path. No isolated gap-map row. At aeca5ceaa
  qwen4_prefill_rows loops over every column and uploads the result and slots separately.
- **Law.** For T columns, n = 3 and B clients, replace 3T host insertions plus two H2D
  copies of 12T + 4B bytes with O(B) border words, one grid on resident IDs and O(1)
  host work per checkpoint. Keep the two tail words available to the checkpoint consumer.
- **Prediction.** 0.08–0.33 of current preparation time for T >= 512 and 0.2–0.8 for
  short inputs. Compare complete context/slot creation including host work and extraction
  of piece tails. Also time an optimistic upload with the host windows prepared.
- **Acceptance.** Require exact windows, slots and tails, including resumed sequences,
  ragged pieces and missing predecessors. At least 1.05x aggregate on valid joint calls.
  No change to other n-grams, the disk stage or a single-prompt input.

