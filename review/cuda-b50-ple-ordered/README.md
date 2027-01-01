## Short PLE post processing with read-only chunk counts

Expose the loop lengths for the two current PLE stream widths at compile time. Each CTA still sums its 8 or 10 key, residual and dot partials, then 32 or 40 value partials, in the same order. Only short calls use the additional entries. The dispatcher selects the actual kernel before querying cooperative residency. No change to convolution history, the planner, workspace layout or the extra grid fence for long calls. No device or model names enter the code.

**Outcome** on five GPUs and 390 eligible cases, geometric mean 1.181× over the deployed entry. 349 cases reached 1.05× and 385 were faster. The ratio to the fastest of the measured controls chosen per trial was 1.121×. Only the cooperative post kernel was timed. Qwen4 (H2048) and Flash-Next (H2560) supply the shapes. All tensors, including the normalization and convolution weights, are generated. No model or end-to-end inference measurements.

### Results

| GPU | Width | Reused µs | Ratio | Rotated µs | Ratio | ≥1.05× | Worst |
|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 2080 Ti | 2048 | 15.535 → 13.733 | 1.131× | 13.030 → 11.765 | 1.107× | 39/39 | 1.067× |
| RTX 2080 Ti | 2560 | 18.629 → 16.096 | 1.158× | 13.773 → 12.087 | 1.140× | 39/39 | 1.104× |
| RTX 3090 | 2048 | 13.019 → 11.666 | 1.116× | 10.129 → 9.411 | 1.077× | 35/39 | 1.025× |
| RTX 3090 | 2560 | 15.287 → 13.384 | 1.142× | 10.730 → 9.906 | 1.082× | 32/39 | 1.012× |
| RTX 4090 | 2048 | 8.532 → 8.056 | 1.059× | 7.262 → 6.929 | 1.048× | 16/39 | 0.978× |
| RTX 4090 | 2560 | 10.230 → 9.326 | 1.097× | 8.542 → 7.775 | 1.099× | 32/39 | 0.971× |
| RTX 5070 Ti | 2048 | 11.619 → 9.097 | 1.277× | 8.877 → 7.340 | 1.209× | 39/39 | 1.054× |
| RTX 5070 Ti | 2560 | 14.154 → 10.564 | 1.340× | 10.390 → 8.641 | 1.203× | 39/39 | 1.077× |
| RTX 5080 | 2048 | 11.015 → 8.439 | 1.305× | 8.609 → 7.038 | 1.223× | 39/39 | 1.063× |
| RTX 5080 | 2560 | 12.993 → 9.498 | 1.368× | 9.904 → 7.798 | 1.270× | 39/39 | 1.086× |

Times are geometric means of the cell medians in microseconds. Ratios use the geometric mean of per-cell median paired ratios, so may differ slightly from the quotient of the two columns. Each row has 29 eligible cases with reused buffers (T1–127, including B2, B4, B8) and 10 separate rotating-address cases (T1–16 and B1–4). Their case mixes differ. Compare times within a column. Each timed group includes plain calls, speculative chains and parent trees. The timed graphs use distinct input and output buffers.

- Reused buffers gave 12.803 → 10.716 µs, 1.195×, 264/290 at least 5% faster. Rotating addresses gave 9.950 → 8.701 µs, 1.144×, 85/100 at least 5% faster. The rotation spans more than twice reported L2 in keys, residuals, norms and convolution weights alone. No claim that every read missed cache.
- All five slower eligible cases occurred on the RTX 4090. The worst was H2560, T24, plain, 14.674 → 15.112 µs (0.971×). The 30 extra fallback checks include other widths and the start of factor reuse, with ratios down to 0.969×. They are excluded from the 390. The dispatcher still uses the shared-factor route above the original threshold.
- Every trial times all alternatives in randomized order and reverses the order. The score for each alternative uses both legs. Controls are stock, forcing the long-call reuse scheme, and an unmodified arithmetic body with a grid-constant parameter. On the final pair the median absolute difference between forward and reverse ratios was about 0.1%.
- A reduction in one kernel need not translate to a visible round gain. For example, the geometric-mean rotated saving on the RTX 4090 at H2048 is 0.333 µs. A 21 µs reduction would require about 64 such calls with no overlap. The replay has no weight-walk companion. Actual grid capacity in the engine can be lower.

### Correctness and earlier failures

Writing constants back to the argument looked promising on CUDA 12.8 but gave a 192–200 byte stack on SM120a with 13.4.59, down to 0.43× in the first screen. Keeping the parameter read-only fixed the issue. Specializing just the gate left some of the benefit unused.

An earlier candidate replay failed the H2048 T127 out-of-place comparison on one RTX 4090. The reset copied pageable host data on stream zero while the next kernel used a nonblocking stream. The last reset was the scratch buffer. This was an ordering bug in the harness. The precise cause of that original mismatch remains unproven. See the failed directory for the original log and incomplete CSV. None of the early timings contribute to the headline result.

The replacement replay waits for resets, including before capture. The kernel source is byte-identical across stable, check, fresh and edges. The rerun checks residuals, history, normalized outputs and **all** scratch words including padding against the deployed route, in place and out of place. All 420 standard and rotated checks passed across five GPUs including T127 on 4090. Another 720 randomized boundary cases passed on 3090, 4090 and 5080, each in both alias modes. They span H2048 T126–128, H2560 T101–103, and two-sequence chains and trees at T63 and T51. The comparison is to the existing device implementation. The in-tree C++ change compares one full call with consecutive chunks and includes a 1792-channel fallback.

CUDA 13.4.59 on Windows compiled the production unit and edited test for SM75/86/89/120a. Net instruction changes +49,920/+49,152/+49,152/+55,936 bytes respectively. Unrelated entries retain their instruction words, but both dynamic post bodies change code generation. The full linked C++ GPU suite was not run. Hardware timing uses Linux CUDA 12.8.93 on SM75/86/89 and 13.4.59 on SM120a.

### Reproduce

Run `python3 verify.py` from the evidence folder with Python 3.10+ and compare stdout to cells.csv. It checks kits, measurements, case counts, rotation coverage and the 720 edge cases. To collect new measurements extract a kit to its own directory, use the matching toolkit, and run these commands with ARCH set to 75, 86, 89 or 120a.

```sh
# check.tgz
bash run.sh "$ARCH" 15 936601 >run.csv 2>test.log
# fresh.tgz
bash run.sh "$ARCH" 11 936643 >run.csv 2>test.log
# edges.tgz
bash run.sh "$ARCH" 24 910357 >run.csv 2>test.log
```

Only experiments check and fresh with selected=1 in cells.csv enter the headline. In those two kits the last arm is the proposed entry, arms 0–2 are the controls in the order above. Each uses the production post body extracted from the translation unit and a standalone cooperative launcher with occupancy determined at runtime. The 15 or 11 trials keep every measured leg. The older pilot, ordered, rom, stable and rotate archives record exploration including the superseded reset sequence. For symbols.csv run `python3 audit.py BEFORE AFTER` with directories containing full-unit objects named final-ARCH-qwen4_ple-qwen4_ple.obj and cuobjdump on PATH. The local comparison uses release optimization and RDC for SM75/86/89, whole-unit compilation for SM120a.
