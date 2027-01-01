## Merge BF16 sampling groups with a 32-bit exact local key

One group of 32 tiles spans 16384 token ids, contained within one
aligned set of 65536. For unadjusted BF16 retain only the high 16 score
bits and the low 16 inverted id bits. Restore the rest from the score sign
and group start before the global merge. Keep adjusted logits in FP32.
The second merge and all published keys retain the original layout.
Expect 5 to 15% for the merge. Check masks, penalties, sign and cross-group
ties as well as very small and full supports.
