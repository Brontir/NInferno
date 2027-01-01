## Pack sampler singleton keys at unit stride

Ordinary greedy sampling currently leaves one eight-byte key at the front
of each 512-byte partial slot. The finishing CTA issues up to 1024 separate
sector reads. Keep one contiguous row per column for the singleton keys and
keep the current workspace reservation. Positive-temperature top_k=1 also
has only one possible token. Its random draw has no state. Reduce that case
with the greedy path and check against that shortcut by itself. Predict
10 to 30% on 128K to 262K finalizers and at least 5% on multiple boards.
Require matching ids and count increments on mixed, tied and adjusted rows.
