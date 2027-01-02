# DFlash grouped scale alignment reproducer

Run from this directory on a native SM80+ build, replacing 89 with 86 or 120a as appropriate.

~~~bash
bash run.sh 89 302359 3 > rows.csv 2> checks.log
~~~

First the program requires byte agreement with the aligned master result after all ten projections and post processing. Kind 0 is aligned. Kind 1 shifts only the fifth value plane by 4 bytes, kind 2 shifts all planes by 8 and kind 3 shifts all keys plus the fifth value plane by 12. Width is the physical width and arg the packed prefix per request. Each of the four kinds covers widths 1, 8, 16, 17, 24, 25 and 32 plus a batch of three with a shortened prefix, a partial row and an empty request. A failing check aborts the script. Timing uses three ABBA or BAAB samples of captured graphs. Both arms are measured twice per sample.

A second process then reruns only the old kernels over the legal four-byte shift. It is isolated because a failed CUDA address check can poison a process. The script prints the old return code on stderr, where 0 means no observed failure, 2 a CUDA failure and 3 a result mismatch. Inspect the error string. This reproducer is not intended for a process running other workloads. Logs retain only the device, seed and outcome lines. The test condition for the report was specifically a CUDA misaligned address.

## Problem and scope

The DFlash2 context operator accepts four-byte-aligned FP16 scale planes. Its grouped projection selects a shared schedule with 8 K warps. Each scale row then carries 32 bytes and the loader issues 16-byte copies. The base pointer can be legal for the operator and misaligned for the transfer. With a four-byte shift on only the fifth V matrix, the previous kernel raised a misaligned address at the next stream synchronization. This affects the KSplit16 and KSplit24 paths, up to 32 packed columns. The wider context projection uses a separate loader addressed by the compact projection draft.

## Implementation

Check all ten scale pointers during dispatch. Naturally aligned planes keep their existing shared schedule. When any one needs it, select Q8ScaleAccess::Direct for the same tile shape. The existing direct path fetches one 32-bit pair from the read-only cache. The row stride and offsets of every K stripe are multiples of four. Keep the eight-way reduction tree, epilogue, graph shape, workspace and cache writes. This draft applies independently of the projection optimization.

## Verification

A separate process reproduces the failure at base 016320005. The corrected path passed 120 shifted cases across 5 GPUs, with matching complete K, V and FP32 scratch bytes against a naturally aligned copy. The harness independently reproduces one head per layer using exact integer group dots, FP32 split sums and a CPU normalization and rotation. The new operator regression offsets only the final V scale plane. It uses the existing graph round trip at 1, 16, 24 and 31 columns.

| GPU | Aligned | Shifted | Original +4-byte V plane | Worst timing ratio |
|---|---:|---:|---|---:|
| RTX 5080 | 8 | 24 | misaligned address | 0.978x |
| RTX 5090 | 8 | 24 | misaligned address | 0.886x |
| RTX 3060 | 8 | 24 | misaligned address | 0.653x |
| RTX 3080 | 8 | 24 | misaligned address | 0.620x |
| RTX 4060 Ti | 8 | 24 | misaligned address | 0.662x |

Timing is diagnostic only. The last column is the lowest aligned-reference time divided by the corrected shifted time among per-shape median paired ratios. The slower fallback is allowed. No valid baseline time exists for the failing pointer. The standalone harness uses extracted schedules and generated matrices. The engine CUDA source compiled for SM89. The C++ regression passed a host syntax check and has not run in the full engine.
