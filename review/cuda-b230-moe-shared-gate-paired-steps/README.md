# Pair adjacent K steps for the one-CTA BF16 shared gate

Use a clean checkout of NInferno at **81784a18b6d77000548888f20103f237a53e0a9a** as the include tree.
No model download or installed NInferno library is needed. The files engine.cuh reproduce
the baseline and trial kernels in the same translation unit. main.cu supplies the harness.
The standalone probe times only the selected operator. The full product still needs the
indicated CTest run. All stages compare to stock and to an independent CPU reference.
See the accompanying harness for exact validation cases and coverage.

```bash
# From this evidence directory. Set repo to the absolute path of the clean checkout.
sm=89
bash screen/build.sh "$sm" "$repo" 9 64113 > repeated-screen.csv
bash revision/build.sh "$sm" "$repo" 13 21967 > repeated-revision.csv
bash confirm/build.sh "$sm" "$repo" 13 90277 > repeated-confirm.csv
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

A and R are identical current kernels for their schedule. D in the
screen combines two splits in one MMA, with an extra check for the final
split. DSM denotes a separate cluster schedule on SM120a tested only in
the screen. In revision B handles complete pairs using a loop and D uses
a complete-round specialization where possible. D in confirmation also
includes the original fallback for K not divisible by 64. RTX 5090 was
screened twice, so its second file in that step has a repeat suffix.
