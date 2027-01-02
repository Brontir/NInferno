# Flatten contiguous NVFP4 activation packing for A4 projections

Use a clean checkout of NInferno at **09c65fda636638937e784fccb1ca8e9cc5f32faa** as the include tree.
No model download or installed NInferno library is needed. The files engine.cuh reproduce
the baseline and trial kernels in the same translation unit. main.cu supplies the harness.
The standalone probe times only the selected operator. The full product still needs the
indicated CTest run. All stages compare to stock and to an independent CPU reference.
See the accompanying harness for exact validation cases and coverage.

```bash
# From this evidence directory. Set repo to the absolute path of the clean checkout.
sm=120a
bash screen/build.sh "$sm" "$repo" 7 54113 > repeated-screen.csv
bash confirm/build.sh "$sm" "$repo" 9 91503 > repeated-confirm.csv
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
timings use generated BF16 data. These are isolated kernel timings.

Screen B, C and D use flat indexing with 256, 128 and 64
threads. F replaces the peak search with paired BF16 max. H
tries a compensated reciprocal as well as flat indexing. The
confirmation keeps the existing pack_a4_group unchanged and uses
the actual old and revised launchers. K is the logical input
width and rows are tokens. Repeated screen suffixes are distinct
runs of the same sweep.

activeHot reuses the same source and destination. activeDRAM
cycles both through at least 128 MiB of combined storage to
stress cache capacity. This is a rotation experiment. The probe
does not measure cache counters. ControlPitch has a leading
dimension 16 larger than K. ControlT128 and ControlT256 check the
tiled TMA scale layouts. For each shape every code and scale
byte and all guards must match stock. The CPU independently
selects the nearest E4M3 scale and E2M1 magnitude, including
even ties, on every third group in sampled rows. It also checks
all padded scales on tiled layouts. Untimed checks include
arbitrary BF16 bit patterns.
