# Batch four mapped packets per lane in the CPU-expert merge

Use a clean checkout of NInferno at **81784a18b6d77000548888f20103f237a53e0a9a** as the include tree.
No model download or installed NInferno library is needed. The files engine.cuh reproduce
the baseline and trial kernels in the same translation unit. main.cu supplies the harness.
The standalone probe times only the selected operator. The full product still needs the
indicated CTest run. All stages compare to stock and to an independent CPU reference.
See the accompanying harness for exact validation cases and coverage.

```bash
# From this evidence directory. Set repo to the absolute path of the clean checkout.
sm=89
bash screen/build.sh "$sm" "$repo" 9 75833 > repeated-screen.csv
bash revision/build.sh "$sm" "$repo" 13 13501 > repeated-revision.csv
bash confirm/build.sh "$sm" "$repo" 19 57773 > repeated-confirm.csv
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

A is stock, R repeats stock, V is the new four-packet kernel. In the
screen B and D cover one or two packets. In the last two stages W is a
deliberately stronger ablation using stock at a reduced grid of two CTAs.
The strict comparison includes W in the fastest median even though this
grid is absent from master. A second script, stock.py, reproduces the
comparison against just master and R and emits W as a separate arm to
stock.csv. merge and idle denote a ready host mailbox and sequence zero.
K is hidden width, rows is tokens. Changed merge calls have K*rows > 2048
and fully aligned packets. The done word is ready before timing and no
worker is computing a host result. Each graph accumulates the same host
sums repeatedly, resetting the output outside each event interval.
