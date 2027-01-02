# Flatten short MMQ prefill epilogues with a single output

Use a clean checkout of NInferno at **09c65fda636638937e784fccb1ca8e9cc5f32faa** as the include tree.
No model download or installed NInferno library is needed. The files engine.cuh reproduce
the baseline and trial kernels in the same translation unit. main.cu supplies the harness.
The standalone probe times only the selected operator. The full product still needs the
indicated CTest run. All stages compare to stock and to an independent CPU reference.
See the accompanying harness for exact validation cases and coverage.

```bash
# From this evidence directory. Set repo to the absolute path of the clean checkout.
sm=89
bash screen/build.sh "$sm" "$repo" 5 44807 > repeated-screen.csv
bash revision/build.sh "$sm" "$repo" 9 38877 > repeated-revision.csv
bash confirm/build.sh "$sm" "$repo" 9 97113 > repeated-confirm.csv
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
timings use generated FP32 data. These are isolated kernel timings.

Format suffix 0 denotes store, 1 residual, 2 squared ReLU, 3 SwiGLU
and 4 GeGLU. K is the output width, rows the token count. The first
screen compares B (four values), C (eight) and an additional D (one
token per grid row) on ungated calls. The revision and confirmation
use D for the proposed dispatcher. Prefill is on in the timed harness.
Residual bytes are reset once per graph, outside events. Separate
correctness launches check a nonzero residual. All outputs and guards
compare bitwise to stock, including untimed arbitrary float patterns.
A scalar FP64 calculation checks sampled finite tokens. Store, residual
and squared ReLU match BF16 rounding. Gates use 0.004 relative plus
1e-9 absolute tolerance. The integrated test switches profiles on the
same plane at 1536 by 17 for all five modes.
