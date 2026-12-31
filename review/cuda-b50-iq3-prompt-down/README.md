# IQ3_XXS Down at prompt widths

The production change is the small launch in the proof, holdout, edge
and mirror archives. The first two archives contain rejected prototypes.
All six archives are self-contained source bundles, without model bytes.
Each has an internal SHA-256 manifest. The model tests request ranges
from the repository and revision in manifest.json. The downloader
verifies the ranges and the whole tensor. The two Qwen3.6-35B-A3B
UD-IQ3_XXS Down tensors each have 256 experts, K=512 and 2048 output
rows. The prefill profile retains their fragment representation.

From this directory use Python 3.10+ and the proposed checkout.

```sh
python3 -B verify.py /path/to/checkout > rebuilt.csv
cmp cells.csv rebuilt.csv
python3 -B check_extra.py /path/to/checkout > paired.csv
cmp mirror.csv paired.csv
```

For GPU replay extract the chosen kit into a fresh empty directory.
Use Linux, CUDA 12.8, a C++ compiler, Python 3 and the tools in run.sh.
On these GPUs substitute 86, 89 or 120a for ARCH. Allow space for the
tensor files and leave the device free of other work.

| Kit | Command after extraction |
|---|---|
| screen | bash run.sh ARCH 5 24801 >run.csv 2>test.log |
| limits | bash run.sh ARCH 7 72530 >run.csv 2>test.log |
| proof | bash run.sh ARCH 9 84341 >run.csv 2>test.log |
| holdout | bash run.sh ARCH 9 66323 >run.csv 2>test.log |
| mirror | bash run.sh ARCH 13 82411 >run.csv 2>test.log |
| edge | bash run.sh ARCH >run.csv 2>test.log |

## Reading the numbers

A is the original 64-slot implementation, B and C the narrower stock
controls (32 and 8), O the extra 32-slot sign-decoder control.
G in proof and holdout calls the proposed launch, after the limits
experiment fixed the minimum CTA count. Screen letters are local
to that experiment. The code in each kit defines the other variants.
The first two screens are for tuning, not counts of independent wins.

Group by phase, GPU, K, rows, token count, job width, skew and bias.
Filter arm G, proof, K=512 for the primary 165 comparisons.
The extra K=256/768 cases remap available blocks and add bias.
Treat them as shape coverage. Holdout uses a different tensor and
long prompts. Routing and activations are generated, not recorded
model traces. Once per geometry, check output against 512 samples
from the FP64 reference, then compare the buffers for each launch.

For each arm, pair its event intervals with A in the same mirrored
trial. Use the median of those ratios divided by the best median
of A/B/C/O (paired_relative_x). Also report the minimum independent
median of the controls divided by the new median (direct_x). A
uses its pooled samples. Both columns matter when the clock drifts.

The 36,864-token 5080 holdout is the one disagreement. It remains
in the table. The separate mirror experiment interleaves all arms
in each shuffled forward and reverse pass. Average the two readings
for an arm, then take the fastest of A/B/C/O within each pair.
In mirror.csv the time columns are medians, paired_x is the median
of the 13 ratios, and win_pairs counts ratios above 1.

Edge is a correctness harness. It drives the outer launch with extra
grid rows, empty and partial jobs, padded strides, all three bias
forms and finite or nonfinite inputs. On the Blackwell run the
dependent launch also has to wait for the job count producer.
No served request, model loading, routing or wall-clock gain is timed.
