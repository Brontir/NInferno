# Publish all expert planes per borrowed cache slot

Use a clean checkout of NInferno at **81784a18b6d77000548888f20103f237a53e0a9a** as the include tree.
No model download or installed NInferno library is needed. The files engine.cuh reproduce
the baseline and trial kernels in the same translation unit. main.cu supplies the harness.
The standalone probe times only the selected operator. The full product still needs the
indicated CTest run. All stages compare to stock and to an independent CPU reference.
See the accompanying harness for exact validation cases and coverage.

```bash
# From this evidence directory. Set repo to the absolute path of the clean checkout.
sm=89
bash screen/build.sh "$sm" "$repo" 9 38121 > repeated-screen.csv
bash confirm/build.sh "$sm" "$repo" 13 81225 > repeated-confirm.csv
python3 report.py
```

Choose the architecture matching the GPU, 75, 86, 89 or 120a.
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
timings use generated expert metadata. These are isolated kernel timings.

A is current stock and R repeats it. D takes one owner per lane, with
256 threads. B in the first round uses one warp. In confirmation, D keeps
the original code below 64 slots. Work names encode direction, number
of planes, percentage of unowned slots requested and whether all planes
are present. A missing full suffix means the middle plane of each bank
is absent. The K column is total experts and rows is borrowed slots.
Accuracy-only cases include nonzero window offsets. The time covers the
metadata kernel only. The copy consumer executes for byte validation.
