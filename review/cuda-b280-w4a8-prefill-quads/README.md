# Pack short W4A8 prefill rows in four-lane groups

Use a clean checkout of NInferno at **09c65fda636638937e784fccb1ca8e9cc5f32faa** as the include tree.
No model download or installed NInferno library is needed. The files engine.cuh reproduce
the baseline and trial kernels in the same translation unit. main.cu supplies the harness.
The standalone probe times only the selected operator. The full product still needs the
indicated CTest run. All stages compare to stock and to an independent CPU reference.
See the accompanying harness for exact validation cases and coverage.

```bash
# From this evidence directory. Set repo to the absolute path of the clean checkout.
sm=89
bash screen/build.sh "$sm" "$repo" 7 63101 > repeated-screen.csv
bash revision/build.sh "$sm" "$repo" 9 51307 > repeated-revision.csv
bash confirm/build.sh "$sm" "$repo" 11 98513 > repeated-confirm.csv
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

Suffixes 1, 2 and 4 identify the group parameter. K is the unpadded
width, rows the token count. Pitch adds eight input values. Pad extends
the unpermuted output to a multiple of 128. In the first screen B splits
the block across four lanes. C, D and F try different peak trees. In
the revision B uses 256 threads and D uses 1024. The confirmation D
is the proposed dispatcher with prefill disabled for the six-row control.
All trials check full stock output bytes and guard regions for codes,
scales and sums. A CPU check inverts the group permutation and checks
finite inputs on sampled tokens. Untimed arbitrary BF16 patterns also
compare byte for byte with stock.
