# IQ3_XXS grouped A16 GateUp · evidence for review

This directory contains a kernel experiment on the invariant, eight-column grouped register MMA schedule. It does not cover R8, the wide schedules or an entire model. The denominator A is the complete existing schedule-0 GateUp kernel from e06a7eb41. There was no change to these sources at d7898eb2c.

## Inputs

* [The manifest](manifest.json) pins the first shard of unsloth/Qwen4-35B-A3B-GGUF, UD-IQ3_XXS, at e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda. The fetch script reads the two block-0 matrices in 32 disjoint ranges. It checks each length, range and digest, then the complete SHA-256 for each matrix. Combined size is 196 MiB. No model data is stored here.
* [The tensor map](layers.json) records the metadata for each GateUp pair. To recompute it run `python3 verify_mix.py /path/to/first-shard.gguf` on a local copy. It verifies the first 11,006,560 bytes. Blocks 0–7 have type 18. Blocks 8–39 have type 21. Block 40 is a separate prediction layer with type 12.
* In [the confirmation](confirm.tgz), actual uses the block-0 tensor pair with H2048 and F512. Synthetic uses the same dimensions and wide uses generated H4096 and F384. Activations and assignments are generated in all three. Real weights are copied in both supported orders and repeated where needed for the bank rotation. The screen and confirmation use different seeds.

## What is compared

The original kernel is A. S keeps the generic kernel and changes only the sign decoder. F uses full K slabs and changes the reduction ownership while preserving the original sum order. In the first screen C isolates full slabs, D adds the signs and E adds the parallel reduction instead. Only F is proposed. The confirmation instantiates the exact candidate before a shared-header refactor. [The SASS check](verify_gate_sass.py) compares that intermediate header with the original and the proposed full translation units. Local instruction parity was checked on sm89. GPU timings use CUDA 12.8.93.

Each [raw](raw) result uses 11 balanced ABBA or BAAB samples. Each timing is microseconds per kernel node averaged over a repeated graph. Before and after times per cell are medians of the two same-arm samples averaged within each trial. The paired speedup is the median of the 11 before/after ratios. Across widths we take geometric means. The extra column in [cells.csv](cells.csv) compares median times against the faster of A and S where S was timed. S is a research ablation, not a second production path.

The frozen primary group is actual, plain bank, format 0 (fragment order), scattered experts at T2,4,8,12,16,24,32. The log also covers T1,33,64, natural order (format 1), relocated banks, repeated experts and a pool of 48 experts (skew). Correctness checks add T129,257, sparse expert IDs, bias, row stride and guard cases. On devices with PDL, the correctness phase includes a delayed producer. Timings use ordinary graph launches. The selected global kernels are launched directly. This harness does not time the planner or application.

## Offline check

```sh
sha256sum --quiet -c SHA256SUMS
python3 verify.py > rebuilt.csv
cmp cells.csv rebuilt.csv
```

The verifier prints all ten widths for the real fragment comparisons as a group. Use [cells.csv](cells.csv) for the seven-width primary subset. Check logs retain the device, launch mode, counts and outcomes. Results of the initial synthetic screen are in [pilot](pilot).

## GPU replay

Run in a fresh copy using a Linux CUDA 12.8 toolkit and Python 3. Use arch 86 on Ampere, 89 on Ada or 120a on Blackwell. The download step requests the public weights described above.

```sh
set -eu
arch=89
mkdir confirm screen
tar xzf confirm.tgz -C confirm
tar xzf screen.tgz -C screen
python3 fetch_public.py
(cd confirm && bash run.sh "$arch" 11 37381 ../gate.bin ../up.bin > run.csv 2> checks.txt)
(cd screen && bash run.sh "$arch" 7 SCDEF > run.csv 2> checks.txt)
python3 confirm/report.py confirm/run.csv
```

To audit compiler output run `python3 /path/to/verify_gate_sass.py /path/to/confirm` from the proposed project checkout with the baseline in local Git history. See the draft for the repository tests.
