# Merge local lists for short MoE cache admissions

Use a clean checkout of NInferno at **016320005cffdffbe23c87a0277f0f85c59404f3** as the include tree.
No model download or installed NInferno library is needed. The files engine.cuh reproduce
the baseline and trial kernels in the same translation unit. main.cu supplies the harness.
The standalone probe times only the selected operator. The full product still needs the
indicated CTest run. All stages compare to stock and to an independent CPU reference.
See the accompanying harness for exact validation cases and coverage.

```bash
# From this evidence directory. Set repo to the absolute path of the clean checkout.
sm=89
bash screen/build.sh "$sm" "$repo" 7 98013 > repeated-screen.csv
bash confirm/build.sh "$sm" "$repo" 11 89273 > repeated-confirm.csv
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

One graph contains eight planner launches on eight independent
copies of the cache. Restore all metadata by device copy before the
start event on each replay. This avoids silently measuring a sequence
of cache hits after one cache fill. R repeats master. D uses the new
victim merge for 1–16 misses, from 256 slots in the screen and above
256 slots in the final check. The CSV records expert count as K and
number of misses as rows. Labels give slot count, plane count p,
heat/access profile s, assignment count a and prefetch flag f.
The four profiles cover random heats, equal heats with empty slots,
frequent ties with repeated assignments, and distinct heats.
The second sweep shuffles slot ownership and the protected slots.

Check victim order by host stable sorts on heat and on priority.
Compare every source and destination, all prefilled sentinel bytes,
updated table pointers for both evicted and arriving experts, owners,
reverse indices, heat, routing count, output pointers, input IDs and
statistics. The probe times the cache planner. Expert transfers,
CPU offload, file access and full model inference are outside the
measurement.
