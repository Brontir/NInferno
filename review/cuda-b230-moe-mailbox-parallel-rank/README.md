# Rank CPU-assisted MoE misses in parallel before capacity assignment

Use a clean checkout of NInferno at **81784a18b6d77000548888f20103f237a53e0a9a** as the include tree.
No model download or installed NInferno library is needed. The files engine.cuh reproduce
the baseline and trial kernels in the same translation unit. main.cu supplies the harness.
The standalone probe times only the selected operator. The full product still needs the
indicated CTest run. All stages compare to stock and to an independent CPU reference.
See the accompanying harness for exact validation cases and coverage.

```bash
# From this evidence directory. Set repo to the absolute path of the clean checkout.
sm=89
bash screen/build.sh "$sm" "$repo" 7 17203 > repeated-screen.csv
bash confirm/build.sh "$sm" "$repo" 9 21917 > repeated-confirm.csv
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
timings use generated expert metadata. These are isolated kernel timings.

Work labels encode boxP for P planes, k for top-K, e for expert
count, p for PCIe share in 256ths, d for skew divisor, c for enabled
admission, a for assignments sent to the CPU in confirmation and m for
misses. K in the CSV is hidden width, rows is tokens. A is stock, R
repeats stock, B changes ranking alone, D changes the mapped transfer
alone, V combines both. The B domain is m>=16. The D domain in the
final sweep is a>0, with aligned buffers and complete packets. The
first sweep omitted the a field, so its transfer results include empty
mailboxes. A stable host sort checks assignment order and capacity.
The mailbox is mapped pinned host memory. No CPU worker consumes it.
Each graph repeats the planner with the same route. A timed admitting
call touches every existing slot to keep ownership steady. The call
counter, heat and sequence continue across launches. Fresh cache slots
are tested separately outside timing. Only planner time is measured.
