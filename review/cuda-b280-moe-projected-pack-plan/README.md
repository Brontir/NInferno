# Pack R8 activations in the projected MoE routing launch

Use a clean checkout of NInferno at **09c65fda636638937e784fccb1ca8e9cc5f32faa** as the include tree.
No model download or installed NInferno library is needed. The files engine.cuh reproduce
the baseline and trial kernels in the same translation unit. main.cu supplies the harness.
The standalone probe times only the selected operator. The full product still needs the
indicated CTest run. All stages compare to stock and to an independent CPU reference.
See the accompanying harness for exact validation cases and coverage.

```bash
# From this evidence directory. Set repo to the absolute path of the clean checkout.
sm=89
bash screen/build.sh "$sm" "$repo" 7 43091 > repeated-screen.csv
bash confirm/build.sh "$sm" "$repo" 9 78553 > repeated-confirm.csv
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

Both the screen and confirmation launch the actual applicable branches
of projected_router_kernel<true> and select_plan_wide_kernel on the
stock side. Confirmation D uses try_packed_plan. The control graphs
contain two nodes per route, D has one. Node counts are checked. K in
the CSV is the unpadded expert-input width, rows the token count.
Format fields e, k and g denote experts, selected ranks and R8 group.
The d field distinguishes generated logits, exact ties and repeated
peaks. The p field requests PDL. Hardware that lacks support uses
the existing ordered launch. There is no separate preceding layer in
this probe. Every case compares complete stock ids, weight bits, job
records, mappings, tickets and R8 activation bytes. CPU checks use
stable score sorting, independent expert-major placement, a scalar
R8 permutation and quantization. The CPU tolerance for the selected
weights is 2e-6 absolute. Stock and proposed GPU weights must match
bit for bit. Guards surround all published output regions.
