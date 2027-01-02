# Batch DFlash local slot resets and host image transfers by plane

Use a clean checkout of NInferno at **5860d1f0203847c7fbde28cd0f57d7e5bf802da5** as the include tree.
No model download or installed NInferno library is needed. The files engine.cuh reproduce
the baseline and trial routines in the same translation unit. main.cu supplies the harness.
The standalone probe times only the selected operator. The full product still needs the
indicated CTest run. All stages compare to stock and to an independent CPU reference.
See the accompanying harness for exact validation cases and coverage.

```bash
# From this evidence directory. Set repo to the absolute path of the clean checkout.
sm=89
bash screen/build.sh "$sm" "$repo" 9 62991 > repeated-screen.csv
bash confirm/build.sh "$sm" "$repo" 13 37091 > repeated-confirm.csv
bash mapped/build.sh "$sm" "$repo" 7 43051 > repeated-mapped.csv
bash dma/build.sh "$sm" "$repo" 7 82991 > repeated-dma.csv
bash host/build.sh "$sm" "$repo" 9 92797 > repeated-host.csv
python3 report.py
```

Choose the architecture matching the GPU, 75, 86, 89 or 120a.
The report script recomputes cells.csv in each folder from raw/*.csv. The reproduction
commands write separate files and leave the archived data unchanged. The screen and
confirmation used different seeds. checks.json records CUDA version and last check per
successful recording. Every measured regression is included in the exported cells.

These are wall-clock times in µs per complete operation on one dedicated CUDA stream.
Eager submission is part of the work. Each side averages two spans. A span times
enqueues through cudaStreamSynchronize using steady_clock, divided by the number
of operations in that span. Time three resets at once in confirmation and two
in screening. Warm up twice per arm. Randomize ABBA or BAAB order. Strict is
the smaller of the median paired ratio and the fastest stock median (pooled
A or independent repeat R) divided by the candidate median. Geometric means
weight all configurations equally. Timings include host and driver overhead.
They exclude full StateImage operations, other components and inference.

The reset screen uses a contiguous array of K/V plane addresses. Confirmation
executes the proposed pitch checks over Tensor views, using the project's tensor
and dtype code in a small standalone layer container. Both arms check zero and
nonzero fill, untouched slots and guards. Confirmation swaps two addresses in
a negative layout test. Only zero is timed. The k and rows fields denote KV head
count and number of slots. Integer planes include their G64 scale bytes.

The checkpoint experiments time a different operation against the
unchanged per-box copies. They use five layers and D128. Here rows denotes the
live frontier, save means device to host, restore means host to device, I/H
is integer or half storage and reg/pin means cudaHostRegister or cudaMallocHost.
Mapped uses one GPU grid reading or writing a mapped checkpoint (including the
pointer attribute lookup). It batches four copies through 256 live rows and one
above. dma and host use depth slices for integral strides and regular copies for other
boxes. They batch three through 127 rows and one above. All compare complete
destinations including untouched suffixes and neighboring slots against CPU
byte ranges. The dma screen used only cudaHostRegister, despite a stale PASS
label inherited from the mapped probe. The host confirmation uses both pin
methods, the actual copy_boxes function and the Tensor view geometry.
Only the pitched implementation ships. The mapped probe was rejected.
All probes used the earlier include tree. The 2a3b0eacc patch base changed
which full model rings transfer on checkpoint copies, leaving DFlash host
and slot reset routines and the tested Tensor functions unchanged.
