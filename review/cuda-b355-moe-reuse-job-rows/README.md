# Reuse expert job counts for untiled MoE staging

Use a clean checkout of NInferno at **5860d1f0203847c7fbde28cd0f57d7e5bf802da5** as the include tree.
No model download or installed NInferno library is needed. The files engine.cuh reproduce
the baseline and trial kernels in the same translation unit. main.cu supplies the harness.
The standalone probe times only the selected operator. The full product still needs the
indicated CTest run. All stages compare to stock and to an independent CPU reference.
See the accompanying harness for exact validation cases and coverage.

```bash
# From this evidence directory. Set repo to the absolute path of the clean checkout.
sm=89
bash screen/build.sh "$sm" "$repo" 7 63119 > repeated-screen.csv
bash confirm/build.sh "$sm" "$repo" 11 29383 > repeated-confirm.csv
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

The CPU forms the histogram from synthetic, unique top-k
routes, splits it into real-sized jobs and stable-sorts
misses from the original counts. It checks every copy
destination, plane pointer, untouched plan bytes, tables
including untouched experts and counters. The test in the
patch also invokes launch_plan and launch_stage together.

Use K for number of experts and rows for total assignments.
Labels encode planes p, shape s (uniform 0 or the same active
set in random order 3), job width w and hit probability h
in percent. Each graph contains eight planner invocations
over the same read-only metadata with counters accumulated.
The nonadmitting cache never changes ownership.

The screen compares against the proposed frequency schedule
on eligible wide banks, then compares against master elsewhere.
B and D each use 1024 threads with four and eight lanes per
expert, respectively. V uses 512 threads and four lanes. The
confirmation excludes the overlap with the frequency schedule.
F is a new ablation using the same priority rank as V but
reading every raw route. A and R repeat the existing planner.
The copy itself, job production and downstream GEMMs are
outside the timer.
