## Problem and scope

The packed attention op accepts BF16 tensors with dense heads and a padded token stride in whole BF16 elements. The kernel always issues 16-byte source transfers and four-byte output stores. A slice starting one element into an allocation, or a token pitch with one extra BF16 element, can therefore fault. An aligned base alone is insufficient.

## Implementation

Check all three source addresses and token pitches, plus the output base. Keep the wide copies and stores when every row is aligned. Specialize the same MMA kernel for natural BF16 alignment otherwise. That version performs scalar BF16 loads, explicitly fills padded packets with zero and writes the two halves of the same rounded output pair. Reject non-BF16-aligned byte addresses. The existing head and feature stride checks guarantee packet alignment within each aligned row. Arithmetic, shared layout, launch dimensions and workspace are unchanged.

## Verification

Baseline 09c65fda6 and patched kernel, compiled with CUDA 12.8. Each faulting baseline probe runs in its own CUDA process. A failure in a corrected layout fails replay.

| GPU | Q offset 2 B | Token pitch +2 B | Output offset 2 B | Fixed layouts matching aligned baseline |
|---|---|---|---|---:|
| RTX 3080 | Misaligned | Misaligned | Misaligned | 48/48 |
| RTX 4060 Ti | Misaligned | Misaligned | Misaligned | 48/48 |
| RTX 5080 | Misaligned | Misaligned | Misaligned | 48/48 |

All nine failures returned cudaErrorMisalignedAddress on the D72, 64-row master kernel. The fixed sweep includes D64 and D72, 16/32/64-row blocks, six misaligned and two aligned layouts each. It compares all output bits against the aligned master, verifies guard and input bytes, and samples three complete rows on each head against double-precision attention. These are isolated GPU-kernel checks on generated tensors. The production launcher compiled for SM75 and SM89 and the added public op tests passed host syntax checking. The full engine was not linked or run. This change addresses correctness and makes no performance claim.

## Replay

Run each replay on a development GPU with no other workload in this CUDA process. The last three probes intentionally reproduce an invalid memory alignment in the original kernel and then exit. Use the native target, for example 86, 89 or 120a.

~~~bash
bash run.sh 89 162912 1 > result.csv
~~~

CSV scenarios are 0 for aligned compact storage, 1 for a Q offset of 2 bytes, 2 for a K offset of 4 bytes, 3 for a V offset of 8 bytes, 4 for a token stride padded by 2 bytes, 5 for output shifted by 2 bytes, 6 for combined Q and output offsets with a padded stride, and 7 for stride padding of a full 16 bytes. The fixed sweep contains 48 cases followed by the three original negative probes. All runs use three heads and two tiles with three padded tail rows. The FP64 cross-check requires squared error below 0.000064 times reference energy plus 1e-10. Bitwise comparison checks every output. The extracted harness invokes both template paths with the dispatcher's address and pitch predicate. It bypasses host shape validation. Timing is not recorded.
