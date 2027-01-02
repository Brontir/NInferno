# Form both tiled NVFP4 activation rows from one load per group

Use a clean checkout of NInferno at **4f786813b44c4d2a890b03721daef0129a9a54c7** as the include tree.
No model download or installed NInferno library is needed. The files engine.cuh reproduce
the baseline and trial kernels in the same translation unit. main.cu supplies the harness.
The standalone probe times only the selected operator. The full product still needs the
indicated CTest run. All stages include checks against the baseline and a sampled finite
reference on CPU. Poison, padding and canary checks run before timing.

```bash
# From this evidence directory. Set repo to the absolute path of the clean checkout.
sm=120a
bash screen/build.sh "$sm" "$repo" 7 48779 > repeated-screen.csv
bash wide/build.sh "$sm" "$repo" 11 50997 > repeated-wide.csv
bash confirm/build.sh "$sm" "$repo" 11 81773 > repeated-confirm.csv
python3 report.py
```

Choose the architecture matching the GPU, 120a only.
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

TP128 and TP256 refer to the number of rows of the scale tile. One token occupies
two rows. The reported rows field is the token count. C bypasses the peak only for
padding rows. P gives the two first-term scale candidates to different lanes. V keeps
the two-scale enumeration within the same lane and retains all groups for rows up to
8,192 in the wide trial and 6,144 in confirmation. F marks the existing path on wider widths and is excluded from reported gains.
The reference enumerates E4M3 and E2M1 levels independently with ties to even, applies
ordered FP32 FMAs to each trial's residuals and locates each term using the tiled scale
and row permutation. Every scale in padded tokens and padded groups must be zero.
Code slots belonging to masked tokens stay untouched.
