# Retain generic FP8 row packets through the scale reduction

Use a clean checkout of NInferno at **81784a18b6d77000548888f20103f237a53e0a9a** as the include tree.
No model download or installed NInferno library is needed. The files engine.cuh reproduce
the baseline and trial kernels in the same translation unit. main.cu supplies the harness.
The standalone probe times only the selected operator. The full product still needs the
indicated CTest run. All stages compare to stock and to an independent CPU reference.
See the accompanying harness for exact validation cases and coverage.

```bash
# From this evidence directory. Set repo to the absolute path of the clean checkout.
sm=120a
bash screen/build.sh "$sm" "$repo" 7 99297 > repeated-screen.csv
bash replicate/build.sh "$sm" "$repo" 7 99297 > repeated-replicate.csv
bash revision/build.sh "$sm" "$repo" 11 10939 > repeated-revision.csv
bash confirm/build.sh "$sm" "$repo" 11 57711 > repeated-confirm.csv
python3 report.py
```

Choose the architecture matching the GPU, 120a only.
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

A is stock, R repeats stock, D is the candidate. The timing graphs
use between 2 and 64 copies per launch depending on the amount of data.
Raw CSVs retain all fp8row cases, including noncontiguous Pitch
rows. The original source includes companion experiments. Their timing
rows are omitted here. Screen and replicate use the same seed on
different GPUs. In each stage, shape data is generated from BF16 inputs.
The CPU oracle enumerates all finite E4M3 levels to choose nearest even,
and checks every group of selected rows. Full generated outputs and
exceptional inputs are compared byte for byte with stock.
The first two runs used an early-exit loop in D and a dynamic-loop
control B. Revision D uses the final four packet/CTA bands. B in the
revision keeps 256 threads up to 16 packets. Confirmation D exercises
both the chosen path and the unmodified fallback above K=16384.


From this directory use `python3 check_identity.py /path/to/checkout` to
print identities for any local source checkout. Run once at the clean
base and once with the production patch applied. The four results
match the base entries and the new review entries respectively. The
script uses the shipped Linux CUDA fact rows and reproduces
`projection_sha256` for the dense families.

For a combined integration of just the generic FP8 row and B128 drafts
at this exact base, both-fp8.txt gives the four expected lines. Verify
the output of check_identity.py on the integrated tree before using
these lines. Any other change in the manifest invalidates them.
