## Keep the leading logprob bucket when it fits in shared memory

The first coarse digit identifies a short suffix of the ordered histogram
that covers every requested key. Its population is known before the second
vocabulary read. When at most 128 keys qualify, collect those keys and rank
them directly, bypassing one whole gather, one bounded scan and two block
scans. Keep radix narrowing when the leading buckets are dense. Expect 10 to
30% on dispersed logits at 128K to 262K. Require exact rows and 5% on
several boards. Inspect constant rows and the capacity boundary separately.
