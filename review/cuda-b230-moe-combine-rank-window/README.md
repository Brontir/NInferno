# Gather the full rank window on short MoE combine grids

Use a clean checkout of NInferno at **81784a18b6d77000548888f20103f237a53e0a9a** as the include tree.
No model download or installed NInferno library is needed. The files engine.cuh reproduce
the baseline and trial kernels in the same translation unit. main.cu supplies the harness.
The standalone probe times only the selected operator. The full product still needs the
indicated CTest run. All stages compare to stock and to an independent CPU reference.
See the accompanying harness for exact validation cases and coverage.

```bash
# From this evidence directory. Set repo to the absolute path of the clean checkout.
sm=89
bash screen/build.sh "$sm" "$repo" 5 40039 > repeated-screen.csv
bash revision/build.sh "$sm" "$repo" 9 95873 > repeated-revision.csv
bash confirm/build.sh "$sm" "$repo" 11 78199 > repeated-confirm.csv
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
timings use generated BF16 data. These are isolated kernel timings.

work topKfF gives number of experts and epilogue. F=1 adds a residual,
F>=2 uses shared output and F>=4 gates it. A and R call the current dispatcher.
B, D and V in screening gather two, four or eight values per lane. D in the
next two rounds calls the proposed dispatcher. The k column denotes hidden
width H and rows denotes T. The changed cells have T * ceil(H/512) <= 96 and
either 1-7 experts or 9-16 experts with T>4. Confirmation uses a PDL launch
for nonfinite validation where supported. The timed arms use ordinary launches.
The residual buffer is reset before each graph, outside the event interval.
Within a graph, each residual launch adds to the output of the previous one.
