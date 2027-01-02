# Reuse a token packet across eight Q8 sparse expert destinations

Use a clean checkout of NInferno at **09c65fda636638937e784fccb1ca8e9cc5f32faa** as the include tree.
No model download or installed NInferno library is needed. The files engine.cuh reproduce
the baseline and trial kernels in the same translation unit. main.cu supplies the harness.
The standalone probe times only the selected operator. The full product still needs the
indicated CTest run. All stages compare to stock and to an independent CPU reference.
See the accompanying harness for exact validation cases and coverage.

```bash
# From this evidence directory. Set repo to the absolute path of the clean checkout.
sm=89
bash screen/build.sh "$sm" "$repo" 7 93101 > repeated-screen.csv
bash revision/build.sh "$sm" "$repo" 7 80391 > repeated-revision.csv
bash half/build.sh "$sm" "$repo" 11 70073 > repeated-half.csv
bash rotate/build.sh "$sm" "$repo" 9 59809 > repeated-rotate.csv
bash repeat/build.sh "$sm" "$repo" 15 78001 > repeated-repeat.csv
bash confirm/build.sh "$sm" "$repo" 9 85901 > repeated-confirm.csv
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

The probe reproduces the nonadaptive materializing branch from
sparse_moe_prefill_kernels.cu. K is 2048 features, rows are slice
tokens. Format suffixes ordered, equal, skew and spread describe
a permutation, repeated choices, a narrow distribution and random
rank offsets. An independent CPU sort by expert then assignment
determines each physical destination. The harness checks every
packed row, inverse index and guard against that reference for stock
and every candidate. A separate set includes arbitrary BF16 patterns.

Confirmation tags r0 reuse both buffers. r1 rotates only the source,
r2 only the destination, r3 both. The rotating graphs cycle through
at least 128 MiB of independently allocated offsets in the selected
buffer (for r3 measured over the larger output). The metadata and
inverse indices remain resident across graph nodes. The rotation
stresses cache capacity and does not guarantee a cache miss on every
transaction. The control inputs include slice boundaries and cases
outside the product dispatch. The measured branch starts with IDs
and local ranks already available. No model or end-to-end claim.
