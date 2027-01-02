# Place CPU offload misses in parallel after the priority sort

Use a clean checkout of NInferno at **016320005cffdffbe23c87a0277f0f85c59404f3** as the include tree.
No model download or installed NInferno library is needed. The files engine.cuh reproduce
the baseline and trial kernels in the same translation unit. main.cu supplies the harness.
The standalone probe times only the selected operator. The full product still needs the
indicated CTest run. All stages compare to stock and to an independent CPU reference.
See the accompanying harness for exact validation cases and coverage.

```bash
# From this evidence directory. Set repo to the absolute path of the clean checkout.
sm=89
bash screen/build.sh "$sm" "$repo" 7 11029 > repeated-screen.csv
bash sweep/build.sh "$sm" "$repo" 11 15107 > repeated-sweep.csv
bash confirm/build.sh "$sm" "$repo" 11 48931 > repeated-confirm.csv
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

One graph contains eight planner launches. The mailbox is
a real CUDA mapped allocation. Count the header and activation writes
in each launch. R repeats master. D uses the new placement, first at
16 or more misses and in the final check at 32 or more, capped at 256.
K and rows are activation width and token count. Labels record the plane
count, k picks/t, e experts, p PCIe share in 256ths, d sampling divisor,
c cache admission, a actual CPU entries and m misses. The first screen
does not encode a. All tokens have distinct picks within a token.
The first token covers the low IDs, subsequent ones sample the full
pool or a smaller pool. A divisor of eight stresses hot experts.

Check the full plan and its guards, source and call pointers, cache
state and heat, statistics, mailbox bytes including activations,
sequence and count against a CPU stable sort and greedy simulation.
Timed inputs use either no cache or reserved slots with no eviction
so repeated calls see the same misses. Extra correctness cases admit
into seven free slots. The test stops at the GPU planner. No GPU copy
of expert weights, CPU expert execution, overlapped work or complete
model latency is included.
