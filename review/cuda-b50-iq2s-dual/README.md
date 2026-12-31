## #2426 on sm_120a with two compiler versions

Follow-up to the 5090 observation in #2436. Each row uses the same
source, bank bytes, CUDA driver, device, timing order and seed for
both builds. Compile CUDA 13.4.59 first and 12.8.93 second. Run 12.8
first and 13.4 second in the same container. This controls for
machine differences within a row. Cooling, clocks and run order
remain possible confounds. Compare the within-build paired speedup.
The 21 spread cells cover Qwen3.6 35B A3B, Gemma 4 26B A4B it and
Inkling 2 Mini. These are expert GateUp kernels with pinned weights,
synthetic activations and top-eight routing.

| Board | 12.8 spread GM | 13.4 spread GM | Qwen T=36,864 at 12.8, µs | Same at 13.4, µs |
|---|---:|---:|---:|---:|
| 5070 Ti | 1.448× | 1.414× | 22,789.9 → 18,294.7 | 22,009.6 → 18,407.6 |
| 5080 | 1.469× | 1.431× | 18,898.0 → 13,782.7 | 18,308.5 → 13,622.9 |
| 5090 | 1.350× | 1.331× | 9,800.7 → 8,585.2 | 9,482.9 → 8,428.5 |

On the 5090 the long-run ratio falls from 1.142× to 1.125×.
At T=8192 in Qwen the two runs are 2246.1 → 1852.7 and
2155.1 → 1801.0 µs respectively. 13.4 improves stock a little
more. The smaller gain on the 5090 survives either toolchain.
Both builds beat the stronger of stock and measured controls by
at least 5% in 63/63 primary cells. Uniform, balanced, long and
synthetic cases are retained separately in cells.csv. No claim
about a served prompt. The different workload, routes and linked
build still matter for comparison with the reviewer's measurement.

## Reproduce

On x86_64 Linux with a compatible CUDA driver, a CUDA 12.8.93
development image, GNU g++, Python 3 and internet access, unpack
kits/both.tgz into an empty folder. It contains the unchanged
kits/proof.tgz sources plus compare.sh, pins.json and setup.py.
The setup reads hash-pinned NVIDIA packages into a private
subdirectory. The three weight fetchers download only the indicated
ranges from public GGUF files and check SHA-256 digests. Nothing
is installed globally. The first 5090 attempt failed a public
range validation before timing and provided no usable samples.
Only successfully validated runs are present.

```sh
bash compare.sh 120a 7 28463 >run.csv 2>test.log
```

cuda128.csv and cuda134.csv hold all timings. From this archive
directory, run the following offline check with Python 3.10+.

```sh
python3 verify.py > rebuilt.csv
cmp cells.csv rebuilt.csv
```

The check compares each original source to the previous proof,
verifies the compiler reports, wheel installation digests, tensor
pins, logged check counts and the complete case and quartet grid.
The primary ratio is the median of seven ABBA ratios divided by the
best control ratio (A, W and P where measured). Absolute times are
medians of each arm's two samples averaged within a quartet. See
[the original experiment](../cuda-b50-iq2s-prompt/README.md)
for workload details and the kernel source mapping.
