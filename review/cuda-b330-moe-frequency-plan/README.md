# Rank large prompt misses by warp histograms

Use a clean checkout of NInferno at **016320005cffdffbe23c87a0277f0f85c59404f3** as the include tree.
No model download or installed NInferno library is needed. The files engine.cuh reproduce
the baseline and trial kernels in the same translation unit. main.cu supplies the harness.
The standalone probe times only the selected operator. The full product still needs the
indicated CTest run. All stages compare to stock and to an independent CPU reference.
See the accompanying harness for exact validation cases and coverage.

```bash
# From this evidence directory. Set repo to the absolute path of the clean checkout.
sm=89
bash screen/build.sh "$sm" "$repo" 7 93101 > repeated-screen.csv
bash compact/build.sh "$sm" "$repo" 9 65491 > repeated-compact.csv
bash direct/build.sh "$sm" "$repo" 7 93179 > repeated-direct.csv
bash concentrated/build.sh "$sm" "$repo" 7 43097 > repeated-concentrated.csv
bash distinct/build.sh "$sm" "$repo" 9 68293 > repeated-distinct.csv
bash resident/build.sh "$sm" "$repo" 11 87157 > repeated-resident.csv
bash confirm/build.sh "$sm" "$repo" 11 10913 > repeated-confirm.csv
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

One graph contains eight planner launches. R repeats master
and D tests the indicated revision. The CSV records expert count E
under K and assignment count A under rows. p gives the number of
pointer planes, h the percentage used to sample resident experts.
For the final three sweeps the active/control prefix records dispatch.
Each consecutive group of eight picks for six planes and sixteen
picks for nine planes is distinct, including the final partial group.
Mode 0 samples the whole bank, 1 draws alternate picks from a pool
of sixteen, 2 cycles through experts and 3 uses the same top set.
Modes 4 through 8 sample 32, 33, 64, 127 and 128 experts. The initial
screens also probe repeated IDs within the assignment stream and
use different hot sets as recorded in main.cu.

CPU count and stable sort determine the exact choice of copies and
their destinations. Compare every plan byte, including untouched
sentinels, output table entries, statistics, input IDs and source
tables. Include null planes, guards, calls with and without statistics
and assignment counts just outside both limits. Time the planner
only. The separate copy kernel, PCIe traffic and model latency are
outside these measurements.
