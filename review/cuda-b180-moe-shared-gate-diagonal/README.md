# Pack logical shared-gate splits into diagonal MMA blocks

Use a clean checkout of NInferno at **4f786813b44c4d2a890b03721daef0129a9a54c7** as the include tree.
No model download or installed NInferno library is needed. The files engine.cuh reproduce
the baseline and trial kernels in the same translation unit. main.cu supplies the harness.
The standalone probe times only the selected operator. The full product still needs the
indicated CTest run. All stages include checks against the baseline and a sampled finite
reference on CPU. Poison, padding and canary checks run before timing.

```bash
# From this evidence directory. Set repo to the absolute path of the clean checkout.
sm=120a
bash screen/build.sh "$sm" "$repo" 7 96811 > repeated-screen.csv
bash turing/build.sh "$sm" "$repo" 13 52439 > repeated-turing.csv
bash plain/build.sh "$sm" "$repo" 13 52439 > repeated-plain.csv
# Ranked experiment only builds on SM120a.
[[ $sm != 120a ]] || bash ranked/build.sh "$sm" "$repo" 9 53051 > repeated-ranked.csv
bash turns/build.sh "$sm" "$repo" 13 78031 > repeated-turns.csv
bash confirm/build.sh "$sm" "$repo" 13 82193 > repeated-confirm.csv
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

CTA is the existing plain single-row schedule. DSM is the existing 8-rank cluster
schedule, available only in the SM120a recordings. Rows are token counts. E, L and B in
the first cluster sweep serialize ranks with different thread counts. D in the plain
and ranked probes packs diagonal blocks. U in the ranked probe always takes two turns.
In the turns probe L uses a loop and U skips empty turns. In confirm, D is the exact
proposed launch and F replays the original for wider calls. Each graph issues 64 calls.
Run ninferno_moe_test --part layers from a build containing the patch for integration.
