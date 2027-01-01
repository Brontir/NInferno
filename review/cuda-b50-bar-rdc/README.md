# First RDC rerun of #2482 at 9745fbb11

Reproduce the original 13-pair bar holdout with seed 14279 and the four-stage
pipeline with 15 pairs and seed 14483. Both kits differ from the original
holdout and pipeline in the device code policy (-rdc=true) and manifest.
Use bash run.sh 86 13 14279 (3090) or 89 for Ada in the extracted holdout
directory, and 15 14483 for the pipeline. CUDA 12.8 with sm_86 and sm_89.
Python 3.10+ verify.py checks the recorded values, then emits cells.csv.
Arm 0 stock, 1 control, 2 four vectors with four-way dot unrolling, 3 eight
vectors with dot unrolling, 4 version first posted with eight vectors and
the default dot loop. Per-cell medians compare forward and reverse trials.
The 49 out of 900 losses for arm 4 are retained. The next revision tests
arm 2 independently with new seeds and changes the arm numbering there.
The graph uses generated weights and compares every logit.
