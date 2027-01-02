# Read packed rank metadata for short Gemma 4 prefill reductions

Use a clean checkout of NInferno at **09c65fda636638937e784fccb1ca8e9cc5f32faa** as the include tree.
No model download or installed NInferno library is needed. The files engine.cuh reproduce
the baseline and trial kernels in the same translation unit. main.cu supplies the harness.
The standalone probe times only the selected operator. The full product still needs the
indicated CTest run. All stages compare to stock and to an independent CPU reference.
See the accompanying harness for exact validation cases and coverage.

```bash
# From this evidence directory. Set repo to the absolute path of the clean checkout.
sm=89
bash screen/build.sh "$sm" "$repo" 7 18577 > repeated-screen.csv
bash confirm/build.sh "$sm" "$repo" 11 10971 > repeated-confirm.csv
python3 report.py
```

Choose the architecture matching the GPU, 86, 89 or 120a.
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

Screen B and C use 8 channels and 32 or 64 threads, D uses 4 channels
and 128 threads, F changes metadata only. In confirmation D uses the
product dispatcher. K denotes hidden size and rows denote tokens.
Equal, skew and spread describe ordered expert packs with different
overlap. Random permutes all slots. Hot replays the same bank. DRAM
rotates the BF16 input banks through at least 128 MiB inside each
captured graph. Each complete graph reads each bank once. Outputs
and metadata stay in place. The number of graph nodes varies with
batch size and is identical across arms. This is a working-set test,
with no hardware cache-counter claim. Correctness checks every BF16
output against stock and guards both ends. A scalar FMA oracle checks
finite inputs on sampled tokens. Arbitrary BF16 patterns compare by
bytes. One RTX 3080 run per independent rental group is included.
