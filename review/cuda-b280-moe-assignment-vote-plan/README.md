# Rank MoE assignments with one vote per warp and expert

Use a clean checkout of NInferno at **09c65fda636638937e784fccb1ca8e9cc5f32faa** as the include tree.
No model download or installed NInferno library is needed. The files engine.cuh reproduce
the baseline and trial kernels in the same translation unit. main.cu supplies the harness.
The standalone probe times only the selected operator. The full product still needs the
indicated CTest run. All stages compare to stock and to an independent CPU reference.
See the accompanying harness for exact validation cases and coverage.

```bash
# From this evidence directory. Set repo to the absolute path of the clean checkout.
sm=89
bash screen/build.sh "$sm" "$repo" 7 93197 > repeated-screen.csv
bash confirm/build.sh "$sm" "$repo" 9 52791 > repeated-confirm.csv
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
timings use generated integer metadata. These are isolated kernel timings.

Format e (or E) is the expert count. K is the selected ranks
per token, rows the tokens, w the job width and d the distribution.
d0 uses shuffled distinct ranks, d1 repeats the same selection for
every token and clears 513 ticket words, d2 samples only the first
four rank groups. Each graph issues 64 calls. The stock launch
reproduces the applicable standalone branches of launch_plan. The
bench has no fused logits selection or expert-matrix work. The
engine's 2048-assignment window path is outside this probe.

The CPU reference walks expert IDs in order, finds each assignment
in input order, and builds fixed-width jobs with a short tail. All
packed tokens, inverse indices, job fields including untouched
regions, counts, zeroed tickets and buffer guards must match.
In addition to timed widths 8 and 32 the harness checks 1, 3 and 7.
