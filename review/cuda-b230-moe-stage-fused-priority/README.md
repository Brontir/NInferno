# Rank and publish independent MoE misses in one pass

Use a clean checkout of NInferno at **81784a18b6d77000548888f20103f237a53e0a9a** as the include tree.
No model download or installed NInferno library is needed. The files engine.cuh reproduce
the baseline and trial kernels in the same translation unit. main.cu supplies the harness.
The standalone probe times only the selected operator. The full product still needs the
indicated CTest run. All stages compare to stock and to an independent CPU reference.
See the accompanying harness for exact validation cases and coverage.

```bash
# From this evidence directory. Set repo to the absolute path of the clean checkout.
sm=89
bash screen/build.sh "$sm" "$repo" 7 28412 > repeated-screen.csv
bash compact/build.sh "$sm" "$repo" 7 58493 > repeated-compact.csv
bash split/build.sh "$sm" "$repo" 7 28425 > repeated-split.csv
bash revision/build.sh "$sm" "$repo" 9 99271 > repeated-revision.csv
bash confirm/build.sh "$sm" "$repo" 13 57607 > repeated-confirm.csv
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

A is stock, R repeats stock and D is the trial. The screening trial
uses packed keys and B is an alternate small-call path. The compact round
reserves keys per warp. In the split experiment D, B and V cover ranking,
publication and both respectively. In revision and confirmation D is the
final complete planner. Rows are total assignments and K is expert count.
Work labels stageNhHdDaAsS give N planes, H nominal percentage of held
experts, D skew divisor or 0 for deterministic cyclic assignments, A actual
distinct experts and S staging slots in confirmation. Changed cells have
A >= 128. The harness tests the independent planner specialization that
launch_stage selects for these inputs. Timing excludes the payload copy.
