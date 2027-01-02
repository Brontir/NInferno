# Exchange standalone MoE prompt scores through one shared row

Use a clean checkout of NInferno at **81784a18b6d77000548888f20103f237a53e0a9a** as the include tree.
No model download or installed NInferno library is needed. The files engine.cuh reproduce
the baseline and trial kernels in the same translation unit. main.cu supplies the harness.
The standalone probe times only the selected operator. The full product still needs the
indicated CTest run. All stages compare to stock and to an independent CPU reference.
See the accompanying harness for exact validation cases and coverage.

```bash
# From this evidence directory. Set repo to the absolute path of the clean checkout.
sm=89
bash screen/build.sh "$sm" "$repo" 7 17203 > repeated-screen.csv
bash revision/build.sh "$sm" "$repo" 11 21233 > repeated-revision.csv
bash confirm/build.sh "$sm" "$repo" 15 85409 > repeated-confirm.csv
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
timings use generated FP32 logits. These are isolated kernel timings.

A is stock, R repeats stock and D is the score exchange. B in the first
run uses the fused planner's bucket certificate for softmax and rank
window for sigmoid. The final chosen path uses the original exact rank
scan. K and rows in the CSV are expert and token counts. The work labels
give top K, flags f (1 sigmoid, 2 bias, 4 scale, 8 disable renormalization)
and input mode m (0 regular, 1 ties, 2 arbitrary bits, 3 adjacent floats,
4 NaN, 5 extreme). active marks the changed dispatch and control the
original paths in the last two stages. The probe calls the two standalone
dispatchers compiled with common helper definitions. Fused selection and
subsequent expert planning are outside the timing interval.

The optional local code-generation check uses python3 compare-code.py
STOCK.obj NEW.obj. Compile src/ops/moe/moe_route.cu at the pinned base
and with the supplied patch, with CUDA 13.4, C++20, -O3, -DNDEBUG,
-DNINFERNO_BUILD_ARCH=86, -DNINFERNO_WITHOUT_NVFP4, -rdc=false,
-arch=sm_86 and the product include paths and generated registry files.
The script compares hashes of instruction words from cuobjdump after
normalizing anonymous-namespace checksums in kernel names. Results apply
to the recorded build. Toolchains and targets can change generated code.
