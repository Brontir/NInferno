### Validate Qwen4 disk-stage hashes once per engram block

- **Regime.** The Qwen4-35B-A3B disk table on an RTX 5090 host. This is host code only.
  No gap-map GPU cell. In qwen4_engram.cpp at aeca5ceaa each of warm and gather_into
  calls the single-column hash for every column.
- **Law.** 16 heads and a trigram. A 256-column read validates 4096 head ranges and
  constructs range diagnostics for each call. Check the descriptor just once, compute
  the two n-gram mixes once per window and retain the same unsigned modulus per head.
- **Prediction.** 0.08–0.33 of hash-only wall time at 16–4096 columns, tapering at
  1–8. Exact rows including EOS, missing predecessors, powers of two and large ranges.
  Require at least 1.05x aggregate on calls of 1–4096 columns. No I/O claim.

