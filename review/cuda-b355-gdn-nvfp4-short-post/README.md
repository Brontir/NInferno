# Reuse projected GDN convolution for short NVFP4 snapshots

Use a clean checkout of NInferno at **5860d1f0203847c7fbde28cd0f57d7e5bf802da5** as the include tree.
No model download or installed NInferno library is needed. The files engine.cuh reproduce
the baseline and trial kernels in the same translation unit. main.cu supplies the harness.
The standalone probe times only the selected operator. The full product still needs the
indicated CTest run. All stages compare to stock and to an independent CPU reference.
See the accompanying harness for exact validation cases and coverage.

```bash
# From this evidence directory. Set repo to the absolute path of the clean checkout.
sm=120a
bash screen/build.sh "$sm" "$repo" 7 11093 > repeated-screen.csv
bash confirm/build.sh "$sm" "$repo" 13 91547 > repeated-confirm.csv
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

Run the exact post step, excluding projection. A and R are
the stock 32-warp NVFP4 post. In screen B calls generic projected
convolution, C and D vary the old schedule to one and two warps.
In confirm B is the proposed wrapper with the 32-token gate.
Mask 0 means no mask, 1 means a clipped tail, 2 means no valid
tokens and 4 means a mask above width. Mode 3 (correctness only)
overwrites an initial slot inside the published range. CUDA uses
a dedicated stream. One event span covers 24 graph nodes. Each
measurement restores state outside the timed interval. The
projected tensor has 10240 BF16 channels in 2048/2048/6144 order.
The CUDA probe can run this post operation on older GPUs. The full
NVFP4 model route requires a native NVFP4 build on Blackwell.
