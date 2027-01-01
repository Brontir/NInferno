# Non-RDC confirmation for #2555 and #2560

Two independent confirmation runs. Unpack a kits archive to its own directory, run bash run.sh ARCH 11 SEED > run.csv with 73427 for ctail and 73531 for clogit. ARCH is 75, 86 or 89. CUDA 12.8 with -rdc=false for these launchers. No changes to the kernels relative to the prior confirmation in each PR. Each sample has a shuffled order and the matching reverse. Timings are per-arm medians, ratios are the median of baseline / proposed after averaging the two directions of each trial.

The shared CSV has one row per device, shape and cache condition. For ctail use h, width and batch, for clogit use n. The other dimensions are zero. cold=1 means one application after 192 MiB of cache pressure. Validate the recorded runs using python -B verify.py > regenerated.csv, then compare to cells.csv. Include losses, small counts and both cache regimes in the review. Blackwell already used -rdc=false in the two original comparisons.
