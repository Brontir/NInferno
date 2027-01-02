# Fold 16-token stripes on lightly loaded wide collector grids

Use a clean checkout of NInferno at **81784a18b6d77000548888f20103f237a53e0a9a** as the include tree.
No model download or installed NInferno library is needed. The files engine.cuh reproduce
the baseline and trial kernels in the same translation unit. main.cu supplies the harness.
The standalone probe times only the selected operator. The full product still needs the
indicated CTest run. All stages compare to stock and to an independent CPU reference.
See the accompanying harness for exact validation cases and coverage.

```bash
# From this evidence directory. Set repo to the absolute path of the clean checkout.
sm=89
bash screen/build.sh "$sm" "$repo" 9 45679 > repeated-screen.csv
bash confirm/build.sh "$sm" "$repo" 11 86203 > repeated-confirm.csv
python3 report.py
```

Choose the architecture matching the GPU, 86, 89 or 120a.
The report script recomputes cells.csv in each folder from raw/*.csv. The reproduction
commands write separate files and leave the archived data unchanged. The screen and
confirmation used different seeds. checks.json records CUDA version and last check per
successful recording. Every measured regression is included in the exported cells.

Each sample compares two CUDA graphs in ABBA or BAAB order. The sample time of
each side is the mean of its two event times per launch. The paired speedup is
the median of the per-sample ratios. The absolute comparison divides the fastest
control median by the candidate median. Controls include the pooled stock side
and an independent identical repeat R. The strict ratio takes the lower of the
paired and absolute ratios. The table gives geometric means over shapes. All
timings use generated BF16 data. These are isolated kernel timings.

A is stock, R repeats stock and D is the narrower stripe. B in the first
run also increases the number of parts in flight. K and rows are reduction
width and token count. C and N mark the column width and output rows.
W is the number of warps per CTA, R1 denotes a single-wave fit for the
narrow stripes. active is the final selected path and control is fallback.
Both use generated sums and powers-of-two scales. chain denotes the Q4_K
projection using generated weights with preparation, tile and collector.
Each tested column width is fixed while the grid uses the board properties
reported at runtime. The host chooses only plans requiring a collector.
Residual output is restored before each graph. For an extra host-only
geometry check, compile colshape.cpp with C++20 and the patched src include
tree. Keep asserts enabled. It expects exactly 98688 mappings, 6625 changed.
