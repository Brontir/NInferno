# Keep the two wide prefill activation rows in register packets

Use a clean checkout of NInferno at **81784a18b6d77000548888f20103f237a53e0a9a** as the include tree.
No model download or installed NInferno library is needed. The files engine.cuh reproduce
the baseline and trial kernels in the same translation unit. main.cu supplies the harness.
The standalone probe times only the selected operator. The full product still needs the
indicated CTest run. All stages compare to stock and to an independent CPU reference.
See the accompanying harness for exact validation cases and coverage.

```bash
# From this evidence directory. Set repo to the absolute path of the clean checkout.
sm=89
bash screen/build.sh "$sm" "$repo" 7 17593 > repeated-screen.csv
bash revision/build.sh "$sm" "$repo" 9 39397 > repeated-revision.csv
bash confirm/build.sh "$sm" "$repo" 11 75357 > repeated-confirm.csv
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

A is stock, R repeats stock and B is the packet path. D in the screen
changes peak arithmetic without the packet layout. O and C denote order
enum index and tile columns. Final active and control mark changed and
unchanged preparation. U and P mark the carveout request or default split.
The projection checks use Q4_K with generated packed weights and N output
rows. chain measures preparation, tile and any collector together on
changed inputs. oldchain measures that sequence on fallback inputs.
The projection harness fixes each column count, derives grid geometry
from runtime GPU properties and uses the existing wide_grid, programmatic
dependency and collector logic. It does not choose weights or routes.
For constant blocks every weight is 1/16 and each activation is 1/4.
Random blocks use two finite scales and random quantized payloads. Graph
times divide by projection count for the chain and by launch count for
the isolated preparation. For grids with no collector the chain has two
launches per invocation, otherwise three.
