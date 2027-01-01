## Return the single requested logprob winner during normalization

On token_logprobs with one alternative, each row currently builds a 4096-bin
histogram during online log-sum-exp, narrows a 36-bit key twice and reads the
whole vocabulary again for the unique key. The normalization already visits
every element in id order within each thread. Keep the first maximum id and
reduce it once, retaining the original FP32 operations. Two full row reads and
three block scans should disappear. Predict 15 to 45% on 128K to 262K rows.
Require a 5% gain on multiple boards and bitwise agreement on all supplied
rows, including mixed requests, ties, NaN and signed zero. Check wider requests
for collateral cost.
