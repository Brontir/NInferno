# Publish long MoE plan jobs from their owning assignment windows

Use a clean checkout of NInferno at **09c65fda636638937e784fccb1ca8e9cc5f32faa** as the include tree.
No model download or installed NInferno library is needed. The files engine.cuh reproduce
the baseline and trial kernels in the same translation unit. main.cu supplies the harness.
The standalone probe times only the selected operator. The full product still needs the
indicated CTest run. All stages compare to stock and to an independent CPU reference.
See the accompanying harness for exact validation cases and coverage.

```bash
# From this evidence directory. Set repo to the absolute path of the clean checkout.
sm=89
bash three/build.sh "$sm" "$repo" 7 43093 > repeated-three.csv
bash screen/build.sh "$sm" "$repo" 7 89253 > repeated-screen.csv
bash repeat/build.sh "$sm" "$repo" 7 43093 > repeated-repeat.csv
bash interim/build.sh "$sm" "$repo" 9 44687 > repeated-interim.csv
bash widths/build.sh "$sm" "$repo" 7 63189 > repeated-widths.csv
bash confirm/build.sh "$sm" "$repo" 7 53417 > repeated-confirm.csv
bash retest/build.sh "$sm" "$repo" 13 11321 > repeated-retest.csv
python3 report.py
python3 windows_summary.py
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

Format e (or E) is the expert count. K is the number of ranks
per token, rows the token count, w the job column width and d the
distribution. d0 shuffles the full expert set, d1 repeats the same
experts and adds 513 ticket words to clear, d2 shuffles from a pool
of four times K experts. A CPU implementation groups assignments
by expert in original order and publishes jobs of the given width.
Every arm must match all tokens, inverse indices, job fields,
including unused sentinels, job total, tickets and guards.

The early three-pass attempt used a count, prefix and scatter.
B uses 256 lanes for the local tile where possible, D 512 lanes.
In the next two screens B is the proposed single-launch 512-lane
tile and D a 1024-lane alternative. The interim check, job-width
check and confirmation use D with eight calls per graph and
separate input seeds. The final confirmation limits dispatch
to at least eight choices per token. In that run 8176 and 8192
round to the same token count for K=32. The report pools their
samples and counts the resulting shape once. R is a second stock execution throughout. The repeated
board suffix denotes a separate recording. The measured branch
uses the window dispatcher. Every probe has at least 2048
assignments and at most 512 experts.

The confirm and retest folders use the same kernel and harness
source with distinct input seeds and repetition counts. Both time a broader
shape-only guard. To isolate the high-pressure subset, take rows labelled
active with E greater than 256 and K times rows greater than 1024 times the
SM count from checks.json.
The production patch keeps the measured guard. The separate high-pressure
summary tests whether a tighter guard would be warranted.
