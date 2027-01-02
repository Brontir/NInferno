# Publish prestaged MoE tables in parallel across expert pages

Use a clean checkout of NInferno at **09c65fda636638937e784fccb1ca8e9cc5f32faa** as the include tree.
No model download or installed NInferno library is needed. The files engine.cuh reproduce
the baseline and trial kernels in the same translation unit. main.cu supplies the harness.
The standalone probe times only the selected operator. The full product still needs the
indicated CTest run. All stages compare to stock and to an independent CPU reference.
See the accompanying harness for exact validation cases and coverage.

```bash
# From this evidence directory. Set repo to the absolute path of the clean checkout.
sm=89
bash screen/build.sh "$sm" "$repo" 9 22841 > repeated-screen.csv
bash confirm/build.sh "$sm" "$repo" 11 21987 > repeated-confirm.csv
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

This joint probe contains two independent kernels. The plan
rows measure the construction of the prestage map. Use rows measure
the next call's pointer publication from an already populated map.
K is the expert count. Rows are staging capacity for plan and number
of routed assignments for use. The format suffix gives six or nine
planes and h the nominal percentage of held experts. Device buffers
stand in for the relocated addresses.

For plan the reference enumerates cold experts in ascending order,
applies capacity, then checks every slot, plan byte and guard,
including untouched fields. For use it checks every active pointer,
inactive sentinel, the plan header and all counters. Both operations
also check source tables and assignment IDs. The timed publication
has counters enabled. Untimed checks include missing planes and
separate cache and counter switches. The graphs repeat each call 64
times. The tests of correctness reset state for each arm. The statistic
increments can accumulate within replay. The bench uses ordinary
stream ordering. It excludes file reads, copies, PCIe traffic, overlap
and full inference. Screen repeats on a GPU are tagged repeat. This proposal concerns only the use rows.
