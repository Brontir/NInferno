# Parallelize route counting before tiled MoE staging

Use a clean checkout of NInferno at **5860d1f0203847c7fbde28cd0f57d7e5bf802da5** as the include tree.
No model download or installed NInferno library is needed. The files engine.cuh reproduce
the baseline and trial kernels in the same translation unit. main.cu supplies the harness.
The standalone probe times only the selected operator. The full product still needs the
indicated CTest run. All stages compare to stock and to an independent CPU reference.
See the accompanying harness for exact validation cases and coverage.

```bash
# From this evidence directory. Set repo to the absolute path of the clean checkout.
sm=89
bash screen/build.sh "$sm" "$repo" 7 92677 > repeated-screen.csv
bash confirm/build.sh "$sm" "$repo" 11 52993 > repeated-confirm.csv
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

The CPU forms a histogram of unique top-8 routes
and stable-sorts the missing experts by descending count.
A valid plan consists of the count, the destinations it
names and the active planes of their source rows. Check all
these values plus both outer guards, counters, all table
entries including inactive experts, and read-only input bytes.
The provisional histograms intentionally overwrite unused
parts of the plan body. That storage has no live output
contract. The regression test also checks the actual copies,
tie breaking and untouched slot padding with a late ID.

K is the expert count and rows the number of assignments.
Labels encode planes p, routing shape s (uniform 0 or the
same active set in random order 3), unused job-width field w
and hit probability h in percent. Each graph contains eight
planner invocations over the same read-only metadata with
counters accumulated. A and R repeat master. The screen
tries eight, sixteen and thirty-two histogram blocks in B,
D and V. The confirmation retests V with new lengths and a
different seed. F uses one CTA with the same priority rule.
The GPU timer includes histogram construction and merge.
Copies, routing and downstream expert arithmetic are excluded.
