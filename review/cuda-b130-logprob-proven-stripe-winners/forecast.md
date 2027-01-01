## Prove the logprob shortlist is complete before rereading the row

Keep one or two local winners per increasing stripe. After the first
histogram the count of all values above the selected bucket, including
the bucket, is known. When the number of local winners meeting the
threshold equals this count, there cannot be a third matching item in
any stripe. Otherwise do the same second pass without reusing the slots.
Measure this against the exact coarse-bucket path and try packing a local
rank or a global token id. Test deliberate collisions, broad ties and the
existing one-token and no-alternative contracts. Expect 5 to 25% on rows
that used the coarse shortcut.
