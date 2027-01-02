# Fuse long Gemma 4 route scans with their assignment maps

Use a clean checkout of NInferno at **016320005cffdffbe23c87a0277f0f85c59404f3** as the include tree.
No model download or installed NInferno library is needed. The files engine.cuh reproduce
the baseline and trial kernels in the same translation unit. main.cu supplies the harness.
The standalone probe times only the selected operator. The full product still needs the
indicated CTest run. All stages compare to stock and to an independent CPU reference.
See the accompanying harness for exact validation cases and coverage.

```bash
# From this evidence directory. Set repo to the absolute path of the clean checkout.
sm=89
bash screen/build.sh "$sm" "$repo" 7 11073 > repeated-screen.csv
bash confirm/build.sh "$sm" "$repo" 11 18517 > repeated-confirm.csv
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

One graph contains twelve mapping operations. Count the complete
scan and index pair as one operation. D in the final check uses
the original short map through 256 tokens and the new map above
it. R repeats stock. In the first screen B used 8 tiles and
512 threads, D used 16 tiles and 1024 threads, and V used
16 tiles and 512 threads. The CSV gives the expert count and
the number of tokens in K and rows. The last label digit denotes
the expert pool. 0 samples all 128 experts, 1 repeats the same
eight, 2 uses 32 and 3 varies by token. Each token has eight
distinct experts. Shuffle the local assignment order in each
eight-token tile to simulate arbitrary atomic counter order.

A host map groups by expert, then by tile and the generated local
rank. Compare every integer in the offsets, both job fields, both
counts and all three assignment maps. The checks include unused
job sentinels and both output guards. The stock base buffer is
internal scratch. It has guards and no reader after the index.
The evidence includes all timed shapes and both rejected layouts.
