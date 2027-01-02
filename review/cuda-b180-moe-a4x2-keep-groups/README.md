# Keep NVFP4 residual inputs live across the expert row peak

Use a clean checkout of NInferno at `4f786813b44c4d2a890b03721daef0129a9a54c7` as the include tree.
No model download or installed NInferno library is needed. The files `engine.cuh` reproduce
the baseline and trial kernels in the same translation unit. `main.cu` supplies the harness.
The standalone probe uses only the explicitly selected op. It does not time the planner,
a model request or its transfers. The full product still needs the indicated CTest run.
The two trees preserve the screened alternatives and the confirmation separately.

```bash
# From this evidence directory. Set repo to the absolute path of the clean checkout.
sm=120a
bash screen/build.sh "$sm" "$repo" 5 4321 > repeated-screen.csv
bash confirm/build.sh "$sm" "$repo" 11 93373 > repeated-confirm.csv
python3 report.py
```

Choose the architecture that matches the actual GPU, 120a only.
`report.py` recomputes `cells.csv` in each folder from `raw/*.csv`. The two reproduction
commands write separate files and leave the archived data unchanged. The screen and
confirmation used different seeds. `checks.json` records the CUDA version and last check
for each successful recording.

The screen and confirmation share the same harness for two separate operators. A4 denotes
the two NVFP4 residuals, MX the narrow MXFP8 pack in value order and XW the interleaved wide
one. Only A4 is the subject of this PR. V retains inputs, P also splits the scale search across
lanes. Q and E use four or eight lanes per MXFP8 block. W is the existing short warp pack.
Only V and Q were taken to confirmation in their respective regimes. Some MX screening
shapes coincide because the second projection has four times as many rows. Equal physical
shapes are pooled, never counted twice. Confirmation uses distinct row counts. The host
reference chooses nearest finite E4M3 and E2M1 levels by distance and even ties, simulates
the FP32 residual updates and ordered FMA error fold, and checks both terms, or the MXFP8
codes and block scales. The full A4x2 code and scale planes and each row's inverse factor
are additionally checked against stock. Unused factor slots retain their initial marker.


Each side is launched from its own CUDA graph on generated BF16 rows with a finite
CPU sample oracle. Check all output bytes and guard regions against stock before timing.
Special rows also exercise signed zeros and nonfinite BF16 values. ABBA and BAAB alternate.
Within a sample take the mean of the two event times per side. The paired ratio is the
median of per-sample ratios. The absolute control is the minimum of the median over all
stock arms, the independent stock repeat R and W where available. Divide this by the
candidate's median time. Strict speedup is the lesser of that ratio and the paired ratio.
Report geometric means over cells and include every timing, regardless of outcome.

