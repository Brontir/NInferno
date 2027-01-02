# Scan sparse route tiles in parallel and offset at index time

Use a clean checkout of NInferno at **016320005cffdffbe23c87a0277f0f85c59404f3** as the include tree.
No model download or installed NInferno library is needed. The files engine.cuh reproduce
the baseline and trial kernels in the same translation unit. main.cu supplies the harness.
The standalone probe times only the selected operator. The full product still needs the
indicated CTest run. All stages compare to stock and to an independent CPU reference.
See the accompanying harness for exact validation cases and coverage.

```bash
# From this evidence directory. Set repo to the absolute path of the clean checkout.
sm=89
bash screen/build.sh "$sm" "$repo" 9 71029 > repeated-screen.csv
bash confirm/build.sh "$sm" "$repo" 13 39879 > repeated-confirm.csv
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

Each graph contains eight scan/index pairs. Eight independent
copies of tile counts are restored by D2D copy before each graph's
first event. On both sides, the two assignment maps alias the
count plane. The inclusive tile matrix uses the old separate base
allocation. The test checks both guards and untouched job slots.
R repeats stock. B/D/V in the screen use groups of 8/16/32 experts.
In confirmation D uses eight above sixteen tiles and the original
two launches for shorter controls.

K is the job width (32 or 64), rows is the token count. The label
suffix records the sampled pool. Zero uses all 256 experts, one
repeats eight, two samples 32 and three varies the size by token.
Keep eight distinct picks per token. Shuffle the assignment order
within each tile to simulate arbitrary atomic counter order.
The CPU oracle groups by expert then tile then local rank and
derives both maps, expert offsets, both job fields, total count
and number of live experts. Check all outputs byte for byte.
Selection, activations, the routed GEMMs and full model latency
are outside this timing.
