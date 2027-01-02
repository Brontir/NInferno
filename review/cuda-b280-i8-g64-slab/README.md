# Share 64-value I8 activation blocks on populated prompt grids

Use a clean checkout of NInferno at **09c65fda636638937e784fccb1ca8e9cc5f32faa** as the include tree.
No model download or installed NInferno library is needed. The files engine.cuh reproduce
the baseline and trial kernels in the same translation unit. main.cu supplies the harness.
The standalone probe times only the selected operator. The full product still needs the
indicated CTest run. All stages compare to stock and to an independent CPU reference.
See the accompanying harness for exact validation cases and coverage.

```bash
# From this evidence directory. Set repo to the absolute path of the clean checkout.
sm=89
bash screen/build.sh "$sm" "$repo" 7 58473 > repeated-screen.csv
bash revision/build.sh "$sm" "$repo" 9 62917 > repeated-revision.csv
bash confirm/build.sh "$sm" "$repo" 11 81779 > repeated-confirm.csv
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

The screen includes B with a linear code walk and four lanes, C with four
lanes in scale order and D with a single lane in code order. Revision and
confirmation use D for the dispatch under test. Controls are unchanged
launches. Each row represents K input values. Pitch adds eight BF16 values
between adjacent rows. Every case checks complete device outputs against
the stock kernel and surrounding canaries. A scalar reference independently
inverts the code permutation and checks finite inputs at a deterministic
sample of rows. The untimed arbitrary BF16 patterns compare by bytes.
See tests/ops/linear/test_generic_linear.cpp for the full-engine regression.
