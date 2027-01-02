# Select projected prefill scores directly from BF16

Use a clean checkout of NInferno at **016320005cffdffbe23c87a0277f0f85c59404f3** as the include tree.
No model download or installed NInferno library is needed. The files engine.cuh reproduce
the baseline and trial kernels in the same translation unit. main.cu supplies the harness.
The standalone probe times only the selected operator. The full product still needs the
indicated CTest run. All stages compare to stock and to an independent CPU reference.
See the accompanying harness for exact validation cases and coverage.

```bash
# From this evidence directory. Set repo to the absolute path of the clean checkout.
sm=89
bash screen/build.sh "$sm" "$repo" 7 17247 > repeated-screen.csv
bash confirm/build.sh "$sm" "$repo" 9 78219 > repeated-confirm.csv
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

One graph contains eight operations. Stock A and R each widen
BF16 scores and optionally pack R8, then select. S widens the same
data then uses the score exchange from #2836 and #2875, merged via master at 5dd775afa.
Include S as an extra control across the entire matrix even outside
its proposed dispatch. In the first screen B reads BF16 directly
with four warps, V adds a shared score row and D tries a compressed
rank window. The final D uses the plain B approach. Graph capture
checks two nodes per operation on each control and one for the trial.

K is the R8 input width and zero disables packing. Rows count tokens.
The tag gives e experts, k picks, g R8 group, d distribution and p PDL
request. The distributions are random quantized scores, all-zero
ties, and periodic positive scores. Use bias, optional scales and
renormalization. Compare the ID and weight bytes and full R8 arrays
against stock. A separate CPU stable sort and sigmoid check the IDs
and weights (absolute tolerance 2e-6 for host math). A host R8 encoder
checks every byte, sum and scale including padding. Output guards
are checked. The plan, expert computation and model latency are
outside these measurements.
